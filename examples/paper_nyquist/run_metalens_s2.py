"""Run the supplementary S2 reconstruction, at the published mesh by default.

Example:
  uv run python examples/paper_nyquist/run_metalens_s2.py --seed 0 --layer-center-y-um -1.5
Use --resolution-nm 50 for a clearly labeled, non-paper-resolution smoke check.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from metalens_s2 import (
    TIME_UNIT,
    S2Config,
    build_case,
    select_horizon,
    symmetric_controls,
)

ROOT = Path(__file__).resolve().parents[2]


def run(config, *, fixed_horizon=None, skip_autodiff=False):
    controls = symmetric_controls(config)
    if fixed_horizon is None:
        print("Selecting focal-field decay horizon...", flush=True)
        steps, termination = select_horizon(config, controls)
        if not termination["decayed"]:
            raise RuntimeError(
                "Decay cap reached; do not report this as a decayed paper benchmark."
            )
    else:
        steps = int(round(fixed_horizon / config.dtau))
        termination = dict(steps=steps, decayed=None, fixed_horizon_override=True)
    print("Horizon", steps, "steps,", steps * config.dtau, "a/c", flush=True)
    # Preserve the published 24*0.005 a/c storage period at coarser smoke meshes,
    # rounding toward MORE sampling. Only at 10 nm is this the paper's M=24.
    stride = (
        24
        if config.resolution_nm == 10
        else max(1, int(np.floor(24 * 0.005 / config.dtau)))
    )
    rows = []
    gradients = {}
    reference = None
    baseline = None
    specs = [] if skip_autodiff else [("autodiff", 1, "increment")]
    specs += [
        ("time", 1, "increment"),
        ("time", stride, "increment"),
        ("time", stride, "field"),
    ]
    for backend, sampling, form in specs:
        print("Evaluating", backend, sampling, form, flush=True)
        problem, _ = build_case(
            config, steps=steps, backend=backend, stride=sampling, overlap=form
        )
        start = perf_counter()
        value, gradient = problem.value_and_grad(controls)
        seconds = perf_counter() - start
        gradient = gradient.astype(np.float64)
        if reference is None:
            reference = gradient
            baseline = problem
        error = float(np.linalg.norm(gradient - reference) / np.linalg.norm(reference))
        print(
            "F(a/c units)",
            value / TIME_UNIT,
            "gradient error",
            error,
            "first call seconds",
            seconds,
            flush=True,
        )
        if backend == "time":
            assert error < 0.002
        rows.append(
            dict(
                backend=backend,
                stride=sampling,
                overlap=form,
                value_si_seconds=value,
                value_a_over_c=value / TIME_UNIT,
                gradient_error_vs_reference=error,
                first_call_seconds=seconds,
                diagnostics=problem.gradient_diagnostics,
            )
        )
        gradients[(backend, sampling, form)] = gradient
    direction = reference * controls * (1 - controls)
    direction /= np.linalg.norm(direction)
    available = np.minimum(controls, 1 - controls)
    feasible = np.min(
        available[abs(direction) > 0] / abs(direction[abs(direction) > 0])
    )
    h = min(0.02, float(feasible) / 4)
    differences = []
    for size in (h, h / 2):
        print("Finite difference step", size, flush=True)
        fd = (
            baseline.value(controls + size * direction)
            - baseline.value(controls - size * direction)
        ) / (2 * size)
        checks = {
            str(k): abs(float(np.sum(g * direction)) - fd) / abs(fd)
            for k, g in gradients.items()
        }
        assert max(checks.values()) < 0.003
        differences.append(
            dict(step=size, derivative_si_seconds=fd, relative_errors=checks)
        )
    report = dict(
        profile="supplement_S2",
        paper_resolution=config.resolution_nm == 10,
        configuration=config.__dict__,
        control_sha256=hashlib.sha256(controls.tobytes()).hexdigest(),
        objective="0.5 * sum_n Ez(focal_point,t_n)^2 * dt; no window or empty normalization",
        objective_unit_conversion="divide SI time integral and gradient by a/c to report Meep time units",
        termination=termination,
        reference="autodiff" if not skip_autodiff else "stride-one time adjoint",
        rows=rows,
        finite_differences=differences,
        exact_published_result_reproduced=False,
        reconstruction_choices=[
            "seed and PCG64 uniform mirrored controls",
            "absolute design-layer y center",
            "source span and default unit source amplitude",
        ],
        solver_differences=[
            "BeamZ CPML versus Meep PML",
            "Meep subpixel/interface conventions have not been cross-validated",
        ],
        meep_reference_executed=False,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layer-center-y-um", type=float, required=True)
    parser.add_argument("--source-span-um", type=float, default=5.2)
    parser.add_argument("--resolution-nm", type=float, default=10.0)
    parser.add_argument("--fixed-horizon", type=float)
    parser.add_argument("--skip-autodiff", action="store_true")
    args = parser.parse_args()
    config = S2Config(
        seed=args.seed,
        layer_center_y_um=args.layer_center_y_um,
        source_span_um=args.source_span_um,
        resolution_nm=args.resolution_nm,
    )
    report = run(
        config, fixed_horizon=args.fixed_horizon, skip_autodiff=args.skip_autodiff
    )
    output = (
        ROOT / "examples/paper_nyquist" / f"results_s2_{args.resolution_nm:g}nm.json"
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output, flush=True)
