"""Run from repository root: uv run python examples/validation/metalens_convergence.py."""

import json
from pathlib import Path

import jax
import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
setup = (
    nbformat.read(ROOT / "examples/notebooks/topology_metalens_2d.ipynb", 4)
    .cells[1]
    .source
)
rows = []
cases = [
    (0.1, 160, 0.95, 0.6),
    (0.05, 160, 0.95, 0.6),
    (0.025, 160, 0.95, 0.6),
    (0.05, 240, 0.95, 0.6),
    (0.025, 240, 0.95, 0.6),
    (0.05, 160, 0.475, 0.6),
    (0.05, 160, 0.95, 0.8),
]
for dx, duration, courant, pml in cases:
    source = (
        setup.replace("dx = 0.10 * um", f"dx = {dx} * um")
        .replace("160e-15", f"{duration}e-15")
        .replace("0.95 * dx", f"{courant} * dx")
        .replace("thickness=0.6*um", f"thickness={pml}*um")
    )
    ns = {}
    exec(compile(source, "<metalens setup>", "exec"), ns)
    rho, score = ns["rho"], ns["score"]
    value, grad = jax.value_and_grad(score)(rho)
    grad = np.asarray(grad)
    direction = grad / np.linalg.norm(grad)
    errors = []
    for h in (0.02, 0.01):
        fd = float((score(rho + h * direction) - score(rho - h * direction)) / (2 * h))
        errors.append(abs(fd - np.linalg.norm(grad)) / np.linalg.norm(grad))
    spectrum = np.asarray(ns["intensity"](rho) @ ns["weights"] / ns["reference"])
    row = dict(
        dx_um=dx,
        duration_fs=duration,
        courant=courant,
        pml_um=pml,
        score=float(value),
        spectrum=spectrum.tolist(),
        fd_errors=[float(e) for e in errors],
        finite=bool(np.all(np.isfinite(grad))),
        outside_zero=bool(np.all(grad[~ns["mask"]] == 0)),
    )
    rows.append(row)
    print(json.dumps(row), flush=True)
    (ROOT / "examples/validation/metalens_convergence.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    del ns, score, grad
    jax.clear_caches()

# Observed convergence thresholds for this reference, not continuum error bounds.
assert all(
    r["finite"] and r["outside_zero"] and max(r["fd_errors"]) < 0.003 for r in rows
)
assert (
    np.max(np.abs(np.array(rows[1]["spectrum"]) / np.array(rows[2]["spectrum"]) - 1))
    < 0.01
)
for a, b in ((1, 3), (2, 4), (1, 5), (1, 6)):
    assert (
        np.max(
            np.abs(np.array(rows[a]["spectrum"]) / np.array(rows[b]["spectrum"]) - 1)
        )
        < 0.002
    )
