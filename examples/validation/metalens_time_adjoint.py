"""Validate full-sampling finite-horizon time adjoint on the metalens."""

import json
from pathlib import Path

import jax
import nbformat
import numpy as np

from beamz.optimization import FieldIntensity, TopologyProblem, TopologySpec

ROOT = Path(__file__).resolve().parents[2]
ns = {}
setup = (
    nbformat.read(ROOT / "examples/notebooks/topology_metalens_2d.ipynb", 4)
    .cells[1]
    .source
)
exec(compile(setup, "<metalens reference>", "exec"), ns)
sim, rho = ns["sim"], ns["rho"]
objective = FieldIntensity(
    "focus", tuple(np.asarray(ns["weights"])), tuple(np.asarray(ns["reference"]))
)
topology = TopologySpec(
    design=sim.design,
    region_mask=ns["mask"],
    resolution=ns["dx"],
    eps_min=1,
    eps_max=4,
    filter_radius=0,
    projection_type="identity",
)
problem = TopologyProblem(
    sim,
    topology,
    objective,
    gradient_backend="time",
    material_sampling="nearest",
)
v0, g0 = jax.value_and_grad(ns["score"])(rho)
v, g = problem.value_and_grad(rho)
error = float(np.linalg.norm(np.asarray(g0) - g) / np.linalg.norm(g0))
print("values", float(v0), v, "full-array relative gradient error", error, flush=True)
np.testing.assert_allclose(v, v0, rtol=2e-6)
assert error < 5e-5
np.testing.assert_array_equal(g[~ns["mask"]], 0)
direction = np.asarray(g0) / np.linalg.norm(g0)
checks = []
for h in (0.02, 0.01):
    fd = float(
        (ns["score"](rho + h * direction) - ns["score"](rho - h * direction)) / (2 * h)
    )
    predicted = float(np.sum(g * direction))
    checks.append(
        dict(
            step=h,
            finite_difference=fd,
            predicted=predicted,
            relative_error=abs(fd - predicted) / abs(fd),
        )
    )
    assert checks[-1]["relative_error"] < 0.003
row = dict(
    duration_fs=160,
    reference_value=float(v0),
    time_adjoint_value=v,
    gradient_relative_error=error,
    finite_differences=checks,
    diagnostics=problem.gradient_diagnostics,
)
(ROOT / "examples/validation/metalens_time_adjoint.json").write_text(
    json.dumps(row, indent=2) + "\n"
)
print(json.dumps(row), flush=True)
