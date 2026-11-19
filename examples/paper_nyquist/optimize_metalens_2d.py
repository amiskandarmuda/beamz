"""Reconstruct the main-text visible metalens optimization and spectral evaluation.

Run from the repository root:
uv run python -m examples.paper_nyquist.optimize_metalens_2d --seed 0 --layer-center-y-um -1.5

The authors do not publish optimizer settings. CLI defaults are explicit
reconstruction choices, not recovered author values. A design snapshot is saved after
every update so a long CPU run remains inspectable.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
import optax

from .metalens_2d import MetalensConfig, build_problem, evaluate_spectrum


def optimize(config, output, *, steps_per_stage=10, learning_rate=0.04):
    problem, initial = build_problem(config)
    mask = np.asarray(problem.topology.region_mask)
    assert config.resolution_nm != 10 or np.count_nonzero(mask) == 10000
    optimizer = optax.adam(learning_rate)
    rho = initial.copy()
    state = optimizer.init(jnp.asarray(rho))
    history = []
    stages = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        profile="main_text_2D_metalens_reconstruction",
        configuration=asdict(config),
        optimizer=dict(
            name="Adam",
            learning_rate=learning_rate,
            betas=stages,
            steps_per_stage=steps_per_stage,
            symmetry="mirror x",
            filter_radius=0,
        ),
        objective="0.5 * sum_t Ez(focus,t)^2 * dt / (a/c)",
        objective_provenance="S5 point integral used to reconstruct main-text time-domain focusing; exact device functional not provided",
        optimization_settings_published=False,
        history=history,
        exact_authors_design_reproduced=False,
    )
    for beta in stages:
        for _ in range(steps_per_stage):
            start = perf_counter()
            value, gradient = problem.value_and_grad(rho, beta=beta)
            gradient = 0.5 * (gradient + gradient[:, ::-1])
            updates, state = optimizer.update(
                -jnp.asarray(gradient), state, jnp.asarray(rho)
            )
            updated = np.where(
                mask, np.clip(rho + np.asarray(updates), 0, 1), 0
            ).astype(np.float32)
            delta = float(np.max(abs(updated - rho)))
            rho = updated
            history.append(
                dict(
                    iteration=len(history) + 1,
                    beta=beta,
                    value_before_update=value,
                    max_density_update=delta,
                    seconds=perf_counter() - start,
                )
            )
            np.savez_compressed(
                output / "design.npz",
                density=rho,
                initial_density=initial,
                mask=mask,
                beta=beta,
            )
            report["gradient_diagnostics"] = problem.gradient_diagnostics
            (output / "optimization.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            print(
                f"step {len(history):3d}, beta={beta:g}, F={value:.8f}, max_update={delta:.4f}, {history[-1]['seconds']:.2f}s",
                flush=True,
            )
    final_beta = stages[-1]
    final_value, final_gradient = problem.value_and_grad(rho, beta=final_beta)
    projected = np.asarray(problem._physical_density(jnp.asarray(rho), final_beta))
    binary = np.where(mask, rho > 0.5, 0).astype(np.float32)
    initial_binary = np.where(mask, initial > 0.5, 0).astype(np.float32)
    report.update(
        final_objective=final_value,
        initial_objective_same_beta=problem.value(initial, beta=final_beta),
        binary_objective=problem.value(binary, beta=final_beta),
        initial_binary_objective=problem.value(initial_binary, beta=final_beta),
        intermediate_material_fraction=float(
            np.mean((projected[mask] > 0.05) & (projected[mask] < 0.95))
        ),
        optimization_termination="explicit reconstruction iteration budget; author convergence criterion unpublished",
    )
    # Compare the sampled method with full-storage and checkpointed AD at the final design.
    checks = []
    for backend, stride in [("autodiff", 1), ("time", 1)]:
        reference, _ = build_problem(config, backend=backend, stride=stride)
        value, gradient = reference.value_and_grad(rho, beta=final_beta)
        error = float(
            np.linalg.norm((gradient - final_gradient).astype(np.float64))
            / np.linalg.norm(gradient.astype(np.float64))
        )
        checks.append(
            dict(
                backend=backend,
                stride=stride,
                value=value,
                nyquist_relative_gradient_error=error,
            )
        )
        print("Final gradient check", checks[-1], flush=True)
        if error >= 0.005:
            raise RuntimeError("Final sampled gradient error exceeds 0.5%.")
    report["final_gradient_checks"] = checks
    # Independent finite difference along a feasible, mirrored direction.
    direction = np.where(mask, np.minimum(rho, 1 - rho), 0) * np.sign(final_gradient)
    direction = 0.5 * (direction + direction[:, ::-1])
    direction /= max(float(np.max(abs(direction))), 1e-30)
    step = min(
        0.002,
        float(
            np.min(
                np.minimum(rho[direction != 0], 1 - rho[direction != 0])
                / abs(direction[direction != 0])
            )
        )
        * 0.5,
    )
    fd = (
        problem.value(rho + step * direction, beta=final_beta)
        - problem.value(rho - step * direction, beta=final_beta)
    ) / (2 * step)
    analytic = float(np.sum(final_gradient.astype(np.float64) * direction))
    report["final_directional_difference"] = dict(
        step=step,
        finite_difference=fd,
        adjoint=analytic,
        relative_error=abs(fd - analytic) / max(abs(fd), abs(analytic), 1e-30),
    )
    (output / "optimization.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / "design.npz",
        density=rho,
        initial_density=initial,
        mask=mask,
        beta=final_beta,
        projected_density=projected,
        binary_density=binary,
    )
    print("Evaluating binary lens: 500–700 nm...", flush=True)
    spectrum = evaluate_spectrum(problem, binary, beta=final_beta)
    (output / "spectrum.json").write_text(json.dumps(spectrum, indent=2) + "\n")
    return report, spectrum


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--layer-center-y-um", type=float, required=True)
    p.add_argument("--steps-per-stage", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=0.04)
    p.add_argument("--resolution-nm", type=float, default=10)
    p.add_argument("--time-steps", type=int, default=6000)
    p.add_argument(
        "--source-profile", choices=("sinc_hamming", "gaussian"), default="sinc_hamming"
    )
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if args.steps_per_stage < 1 or args.learning_rate <= 0:
        p.error("Positive iteration count and learning rate required.")
    cfg = MetalensConfig(
        seed=args.seed,
        layer_center_y_um=args.layer_center_y_um,
        resolution_nm=args.resolution_nm,
        time_steps=args.time_steps,
        source_profile=args.source_profile,
    )
    if args.output is None:
        if args.resolution_nm == 10 and args.time_steps == 6000:
            name = (
                "main_text_results"
                if args.source_profile == "sinc_hamming"
                else "gaussian_control_results"
            )
        else:
            name = f"{args.source_profile}_{args.resolution_nm:g}nm_{args.time_steps}steps_results"
        args.output = Path("examples/paper_nyquist") / name
    optimize(
        cfg,
        args.output,
        steps_per_stage=args.steps_per_stage,
        learning_rate=args.learning_rate,
    )
