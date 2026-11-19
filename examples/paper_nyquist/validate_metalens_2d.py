"""Post-optimization duration and initial-versus-final spectral checks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .metalens_2d import MetalensConfig, build_problem, evaluate_spectrum
from .plot_metalens_2d import plot_results


def validate(directory=Path("examples/paper_nyquist/main_text_results")):
    report = json.loads((directory / "optimization.json").read_text())
    config = MetalensConfig(**report["configuration"])
    full_spectrum = json.loads((directory / "spectrum.json").read_text())
    if not all(full_spectrum["valid"]):
        raise RuntimeError("The full-band spectrum contains missing focal minima.")
    with np.load(directory / "design.npz") as data:
        binary = data["binary_density"]
        initial_binary = np.where(
            data["mask"], data["initial_density"] > 0.5, 0
        ).astype(np.float32)
        rho = data["density"]
        beta = float(data["beta"])
    problem, _ = build_problem(config)
    longer, _ = build_problem(replace(config, time_steps=2 * config.time_steps))
    print("Checking doubled simulation duration...", flush=True)
    objective = problem.value(binary, beta=beta)
    extended = longer.value(binary, beta=beta)
    objective_change = abs(extended - objective) / max(abs(extended), 1e-30)
    initial_spectrum = evaluate_spectrum(problem, initial_binary, beta=beta)
    (directory / "initial_spectrum.json").write_text(
        json.dumps(initial_spectrum, indent=2) + "\n"
    )
    short = evaluate_spectrum(
        problem, binary, beta=beta, wavelengths_nm=[500, 550, 600, 650, 700]
    )
    long = evaluate_spectrum(
        problem,
        binary,
        beta=beta,
        wavelengths_nm=[500, 550, 600, 650, 700],
        steps=2 * config.time_steps,
    )
    short_eff = np.asarray(short["focusing_efficiency"], dtype=float)
    long_eff = np.asarray(long["focusing_efficiency"], dtype=float)
    change = np.abs(long_eff - short_eff)
    checks = dict(
        binary_objective=objective,
        extended_binary_objective=extended,
        objective_relative_duration_change=objective_change,
        efficiency_wavelengths_nm=short["wavelengths_nm"],
        focusing_efficiency=short_eff.tolist(),
        extended_focusing_efficiency=long_eff.tolist(),
        efficiency_absolute_duration_change=change.tolist(),
        final_design_mirror_error=float(np.max(abs(rho - rho[:, ::-1]))),
        duration_check_passed=bool(
            objective_change < 0.001
            and np.isfinite(change).all()
            and np.max(change) < 0.005
        ),
    )
    (directory / "accuracy.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks, flush=True)
    print(plot_results(directory), flush=True)
    if not checks["duration_check_passed"]:
        raise RuntimeError(
            "Duration convergence failed; inspect saved checks rather than claim convergence."
        )
    return checks


if __name__ == "__main__":
    validate()
