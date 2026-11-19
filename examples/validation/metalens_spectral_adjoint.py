"""Validate metalens spectral adjoint against the original discrete reference."""

import argparse
import json
from pathlib import Path

import jax
import nbformat
import numpy as np

from beamz.optimization import FieldIntensity, TopologyProblem, TopologySpec

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dx-um", type=float, choices=(0.1, 0.05), default=0.1)
args = parser.parse_args()
ns = {}
setup = (
    nbformat.read(ROOT / "examples/notebooks/topology_metalens_2d.ipynb", 4)
    .cells[1]
    .source
)
setup = setup.replace("dx = 0.10 * um", f"dx = {args.dx_um} * um")
exec(compile(setup.replace("160e-15", "400e-15"), "<metalens reference>", "exec"), ns)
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
auto = TopologyProblem(
    sim, topology, objective, checkpoint_interval=None, material_sampling="nearest"
)
adjoint = TopologyProblem(
    sim, topology, objective, gradient_backend="frequency", material_sampling="nearest"
)
v0, g0 = jax.value_and_grad(ns["score"])(rho)
v1, g1 = auto.value_and_grad(rho)
v2, g2 = adjoint.value_and_grad(rho)
relative = float(np.linalg.norm(g2 - g1) / np.linalg.norm(g1))
print(
    "values",
    float(v0),
    v1,
    v2,
    "spectral gradient relative error",
    relative,
    flush=True,
)
print("diagnostics", adjoint.gradient_diagnostics, flush=True)
np.testing.assert_allclose(v1, v0, rtol=2e-6)
np.testing.assert_allclose(g1, g0, rtol=1e-4, atol=1e-6)
np.testing.assert_allclose(v2, v1, rtol=2e-6)
assert relative < 0.005
assert np.all(g2[~ns["mask"]] == 0)
direction = g1 / np.linalg.norm(g1)
checks = []
for h in (0.02, 0.01):
    fd = (auto.value(rho + h * direction) - auto.value(rho - h * direction)) / (2 * h)
    actual = float(np.sum(g2 * direction))
    error = abs(fd - actual) / abs(fd)
    checks.append(
        dict(
            step=h,
            finite_difference=fd,
            spectral_derivative=actual,
            relative_error=error,
        )
    )
    assert error < 0.005
row = dict(
    dx_um=args.dx_um,
    duration_fs=400,
    reference_value=float(v0),
    autodiff_value=v1,
    spectral_value=v2,
    gradient_relative_error=relative,
    finite_differences=checks,
    diagnostics=adjoint.gradient_diagnostics,
)
filename = (
    "metalens_spectral_adjoint.json"
    if args.dx_um == 0.1
    else "metalens_spectral_adjoint_50nm.json"
)
(ROOT / "examples/validation" / filename).write_text(json.dumps(row, indent=2) + "\n")
print(json.dumps(row), flush=True)
