"""Measure explicit-stride overlap accuracy/storage/runtime on the 2D metalens.

Run from the repository root. The source cutoff is a descriptive FFT threshold,
not a certified bandlimit for the forward field or finite-horizon adjoint.
"""

import json
from pathlib import Path
from time import perf_counter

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
exec(compile(setup.replace("160e-15", "400e-15"), "<metalens>", "exec"), ns)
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
value_ad, gradient_ad = jax.value_and_grad(ns["score"])(rho)
gradient_ad = np.asarray(gradient_ad, dtype=np.float64)
direction = gradient_ad / np.linalg.norm(gradient_ad)
finite_differences = [
    float(
        (ns["score"](rho + h * direction) - ns["score"](rho - h * direction)) / (2 * h)
    )
    for h in (0.02, 0.01)
]
source_spectrum = abs(np.fft.rfft(ns["signal"]))
source_frequencies = np.fft.rfftfreq(len(ns["signal"]), ns["dt"])
source_cutoff = float(
    source_frequencies[source_spectrum >= 1e-6 * source_spectrum.max()].max()
)
rows = []
reference = None
for backend, stride in [("time", s) for s in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)] + [
    ("frequency", 1)
]:
    problem = TopologyProblem(
        sim,
        topology,
        objective,
        gradient_backend=backend,
        material_sampling="nearest",
        sampling_stride=stride,
    )
    start = perf_counter()
    value, gradient = problem.value_and_grad(rho)
    first_seconds = perf_counter() - start
    timings = []
    for _ in range(2):
        start = perf_counter()
        value, gradient = problem.value_and_grad(rho)
        timings.append(perf_counter() - start)
    gradient = gradient.astype(np.float64)
    if reference is None:
        reference = gradient
        assert (
            np.linalg.norm(reference - gradient_ad) / np.linalg.norm(gradient_ad) < 5e-5
        )
    np.testing.assert_allclose(value, value_ad, rtol=2e-6)
    diagnostics = problem.gradient_diagnostics
    stored_bytes = diagnostics.get(
        "stored_design_history_bytes",
        diagnostics.get("stored_design_dft_values", 0) * 8,
    )
    error = float(np.linalg.norm(gradient - reference) / np.linalg.norm(reference))
    projection = float(np.vdot(gradient, direction))
    directional_errors = [abs(projection - fd) / abs(fd) for fd in finite_differences]
    row = dict(
        directional_fd_relative_errors=directional_errors,
        backend=backend,
        stride=stride,
        value=value,
        gradient_relative_error=error,
        gradient_cosine=float(
            np.vdot(gradient, reference)
            / (np.linalg.norm(gradient) * np.linalg.norm(reference))
        ),
        retained_forward_design_bytes=stored_bytes,
        first_call_seconds=first_seconds,
        warmed_seconds=float(np.median(timings)),
        warmed_samples_seconds=timings,
        diagnostics=diagnostics,
    )
    rows.append(row)
    print(json.dumps(row), flush=True)
    report = dict(
        duration_fs=400,
        dx_nm=100,
        dt_seconds=float(ns["dt"]),
        source_amplitude_threshold=1e-6,
        source_fft_cutoff_hz=source_cutoff,
        source_only_nyquist_stride=int(np.floor(1 / (2 * source_cutoff * ns["dt"]))),
        autodiff_value=float(value_ad),
        stride_one_autodiff_gradient_relative_error=float(
            np.linalg.norm(reference - gradient_ad) / np.linalg.norm(gradient_ad)
        ),
        rows=rows,
    )
    (ROOT / "examples/validation/metalens_sampled_adjoint.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    del problem
    jax.clear_caches()
# A conservative tested stride, and an intentional aliasing case. These are
# regression checks for this fixed experiment, not universal stride guarantees.
by_stride = {r["stride"]: r for r in rows if r["backend"] == "time"}
assert by_stride[4]["gradient_relative_error"] < 0.005
assert max(by_stride[4]["directional_fd_relative_errors"]) < 0.005
assert (
    by_stride[12]["gradient_relative_error"] > by_stride[4]["gradient_relative_error"]
)
assert (
    by_stride[4]["retained_forward_design_bytes"]
    < by_stride[1]["retained_forward_design_bytes"] / 3.9
)
