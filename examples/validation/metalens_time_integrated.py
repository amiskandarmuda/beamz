"""Frequency-free metalens objective, automatic stride and overlap comparison.

Run from the repository root. The time-integrated objective is intentionally
separate from the notebook's three-frequency score; their values are not compared.
"""

import json
from pathlib import Path
from time import perf_counter

import nbformat
import numpy as np

import beamz as bz
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem, TopologySpec

ROOT = Path(__file__).resolve().parents[2]
ns = {}
setup = (
    nbformat.read(ROOT / "examples/notebooks/topology_metalens_2d.ipynb", 4)
    .cells[1]
    .source
)
exec(compile(setup.replace("160e-15", "400e-15"), "<metalens>", "exec"), ns)
recorder = bz.FieldRecorder(
    ("Ez",),
    interval=1,
    name="focus_time",
    center=ns["monitor"].center,
    size=ns["monitor"].size,
)
sim = ns["sim"].updated_copy(monitors=[recorder], normalize_source=None)
solver = sim.differentiable(backend="jax")
empty = np.asarray(solver().recorded_fields[0], dtype=np.float64).reshape(
    len(sim.time), -1
)
# The recorder uses transverse cell centers (the DFT monitor uses nodes).
# Rebuild overlap weights for the same physical 0.2 um focal window.
assert np.isclose(empty.shape[1] * ns["dx"], ns["aperture"], rtol=1e-8)
y = (np.arange(empty.shape[1]) + 0.5) * ns["dx"] - ns["aperture"] / 2
weights = np.maximum(
    0.0, np.minimum(y + ns["dx"] / 2, 0.1e-6) - np.maximum(y - ns["dx"] / 2, -0.1e-6)
)
weights /= weights.sum()
reference = float(np.sum(empty**2 @ weights) * solver.program.config.dt)
objective = TimeIntegratedIntensity("focus_time", tuple(weights), reference)
topology = TopologySpec(
    design=sim.design,
    region_mask=ns["mask"],
    resolution=ns["dx"],
    eps_min=1,
    eps_max=4,
    filter_radius=0,
    projection_type="identity",
)
rho = ns["rho"]
base = TopologyProblem(sim, topology, objective, material_sampling="nearest")
value_ad, gradient_ad = base.value_and_grad(rho)
reference_gradient = gradient_ad.astype(np.float64)
direction = gradient_ad / np.linalg.norm(gradient_ad)
fds = [
    (base.value(rho + h * direction) - base.value(rho - h * direction)) / (2 * h)
    for h in (0.02, 0.01)
]
rows = []
problems = {}
for form, stride in [
    ("increment", 1),
    ("field", 1),
    ("increment", "auto"),
    ("field", "auto"),
    ("increment", 6),
    ("field", 6),
    ("increment", 12),
    ("field", 12),
]:
    problem = TopologyProblem(
        sim,
        topology,
        objective,
        material_sampling="nearest",
        gradient_backend="time",
        overlap_form=form,
        sampling_stride=stride,
        sampling_max_frequency=3.6e14,
        sampling_safety_factor=1.25,
    )
    start = perf_counter()
    value, gradient = problem.value_and_grad(rho)
    first_seconds = perf_counter() - start
    start = perf_counter()
    value, gradient = problem.value_and_grad(rho)
    warm = perf_counter() - start
    error = float(
        np.linalg.norm(gradient.astype(np.float64) - reference_gradient)
        / np.linalg.norm(reference_gradient)
    )
    fd_errors = [abs(float(np.sum(gradient * direction)) - fd) / abs(fd) for fd in fds]
    row = dict(
        form=form,
        requested_stride=stride,
        resolved_stride=problem.sampling_stride,
        value=value,
        gradient_relative_error=error,
        finite_difference_relative_errors=fd_errors,
        first_call_seconds=first_seconds,
        warmed_seconds=warm,
        diagnostics=problem.gradient_diagnostics,
    )
    print(json.dumps(row), flush=True)
    rows.append(row)
    np.testing.assert_allclose(value, value_ad, rtol=2e-6)
    if stride == 1:
        assert error < 5e-5
    if stride == "auto":
        assert error < 0.01
    problems[(form, stride)] = problem

# Small optimization smoke comparison; normalized step and backtracking keep
# both designs feasible. This is not a reproduction of the paper's optimization.
trajectories = {}
for key in [("field", 1), ("field", "auto")]:
    problem = problems[key]
    density = rho.copy()
    trajectory = [problem.value(density)]
    for _ in range(4):
        value, gradient = problem.value_and_grad(density)
        step = 0.05 / max(float(np.max(abs(gradient))), 1e-20)
        for _attempt in range(8):
            candidate = np.clip(density + step * gradient, 0, 1)
            proposed = problem.value(candidate)
            if proposed >= value - 1e-6:
                break
            step *= 0.5
        assert proposed >= value - 1e-6
        density = candidate
        trajectory.append(proposed)
    assert trajectory[-1] > trajectory[0]
    trajectories[str(key)] = trajectory
    print("optimization", key, trajectory, flush=True)
report = dict(
    duration_fs=400,
    dx_nm=100,
    objective="time_integrated_intensity",
    reference_integral=reference,
    autodiff_value=value_ad,
    declared_max_frequency_hz=3.6e14,
    sampling_safety=1.25,
    rows=rows,
    optimization_trajectories=trajectories,
)
(ROOT / "examples/validation/metalens_time_integrated.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
