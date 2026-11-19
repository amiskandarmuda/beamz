"""Fine-mesh gradient check; run from repository root (CPU run can take tens of minutes)."""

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


# Compact C2 bumps, entirely inside the design region. Peak density change is
# independent of mesh; never normalize a direction by its discrete pixel norm.
def bump(q):
    return np.maximum(1 - q**2, 0) ** 3


for dx in (0.025, 0.0125, 0.00625):
    ns = {}
    source = setup.replace("dx = 0.10 * um", f"dx = {dx} * um").replace(
        "160e-15", "240e-15"
    )
    source = source.replace("checkpoint_interval=0", "checkpoint_interval=None")
    exec(compile(source, "<metalens setup>", "exec"), ns)
    rho, score = ns["rho"], ns["score"]
    value, gradient = jax.value_and_grad(score)(rho)
    gradient = np.asarray(gradient)
    x, y = ns["x"] / 1e-6, ns["y"] / 1e-6
    directions = {
        "central_patch": bump((x - 3) / 0.4) * bump((y - 3) / 0.7),
        "upper_patch": bump((x - 3) / 0.4) * bump((y - 4.1) / 0.6),
        "lower_patch": bump((x - 3) / 0.4) * bump((y - 1.9) / 0.6),
        "broad_patch": bump((x - 3) / 0.45) * bump((y - 3) / 1.8),
    }
    results = {}
    for name, direction in directions.items():
        direction = direction.astype(np.float32)
        predicted = float(np.sum(gradient * direction))
        fds = [
            float((score(rho + h * direction) - score(rho - h * direction)) / (2 * h))
            for h in (0.005, 0.0025)
        ]
        error = max(abs(fd - predicted) for fd in fds) / max(abs(predicted), 1e-8)
        print(
            f"dx={dx * 1000:g} nm, {name}: derivative={predicted:.8g}, FD error={error:.3%}",
            flush=True,
        )
        results[name] = dict(
            derivative=predicted, finite_differences=fds, max_relative_fd_error=error
        )
    row = dict(
        dx_um=dx,
        duration_fs=240,
        checkpoint_interval="sqrt(T)",
        score=float(value),
        perturbations=results,
    )
    if dx == 0.025:
        previous = json.loads(
            (
                ROOT / "examples/validation/metalens_gradient_convergence.json"
            ).read_text()
        )[-1]
        for name in results:
            np.testing.assert_allclose(
                results[name]["derivative"],
                previous["perturbations"][name]["derivative"],
                rtol=1e-5,
                atol=1e-7,
            )
    rows.append(row)
    print(json.dumps(row), flush=True)
    (ROOT / "examples/validation/metalens_gradient_refinement.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    del ns, score, gradient
    jax.clear_caches()
assert all(
    p["max_relative_fd_error"] < 0.01 for r in rows for p in r["perturbations"].values()
)
