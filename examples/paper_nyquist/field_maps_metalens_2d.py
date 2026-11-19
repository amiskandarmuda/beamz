"""Post-process five field-intensity maps with online DFTs, no full time history.

This is a forward visualization pass. It does not enter the optimizer or
replace its frequency-free objective. FDTD remains at 10 nm; maps are sampled
on every other spatial node (20 nm) and normalized separately for display.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from beamz.simulation import kernels
from beamz.simulation.execute import build_step_context, forward_step

from .metalens_2d import MetalensConfig, build_problem


def field_maps(problem, density, *, beta, temporal_stride=None):
    cfg = problem._example_config
    simulation = problem.material_simulation(density, beta=beta).updated_copy(
        monitors=[]
    )
    solver = simulation.differentiable(backend="jax")
    program = solver.program
    context = build_step_context(program)
    kernel = kernels.select_update_kernel(context)
    coefficients = solver.coefficients()
    spatial_stride = max(1, round(20 / cfg.resolution_nm))
    y0 = round(cfg.pml_um * 1e-6 / cfg.dx)
    x0 = y0
    ny = round(cfg.core_height_um * 1e-6 / cfg.dx)
    nx = round(cfg.core_width_um * 1e-6 / cfg.dx)
    rows = slice(y0, y0 + ny + 1, spatial_stride)
    cols = slice(x0, x0 + nx + 1, spatial_stride)
    wavelengths = np.array([500, 550, 600, 650, 700])
    frequency = 299792458.0 / (wavelengths * 1e-9)
    n_steps = program.config.num_steps
    stride = problem.sampling_stride if temporal_stride is None else temporal_stride
    times = (np.arange(n_steps, dtype=np.float64) + 1) * cfg.dt
    # Host float64 phases prevent optical phase loss from float32 absolute time.
    phase = jnp.asarray(
        np.exp(-2j * np.pi * times[:, None] * frequency[None, :]), dtype=jnp.complex64
    )
    initial = solver.initial_state
    zero = jnp.zeros((5, *initial.ez[rows, cols].shape), dtype=jnp.complex64)

    @jax.jit
    def run():
        def step(carry, _):
            state, dft = carry
            index = state.current_step
            after = forward_step(
                state,
                ctx=context,
                coeffs=coefficients,
                program=program,
                update_kernel=kernel,
                observation_time=initial.t
                + (index + 1).astype(jnp.float32) * context.dt_scalar,
            )
            dft = jax.lax.cond(
                index % stride == 0,
                lambda a: (
                    a
                    + after.ez[rows, cols][None, :, :]
                    * phase[index, :, None, None]
                    * jnp.minimum(stride, n_steps - index)
                ),
                lambda a: a,
                dft,
            )
            return (after, dft), None

        return jax.lax.scan(step, (initial, zero), None, length=n_steps)[0][1] * (
            2 / n_steps
        )

    phasors = np.asarray(run())
    x = (np.arange(x0, x0 + nx + 1, spatial_stride) * cfg.dx - cfg.width / 2) / 1e-6
    y = (np.arange(y0, y0 + ny + 1, spatial_stride) * cfg.dx - cfg.height / 2) / 1e-6
    return wavelengths, x, y, phasors


def save_maps(directory=Path("examples/paper_nyquist/main_text_results")):
    report = json.loads((directory / "optimization.json").read_text())
    cfg = MetalensConfig(**report["configuration"])
    with np.load(directory / "design.npz") as data:
        binary = data["binary_density"]
        beta = float(data["beta"])
    problem, _ = build_problem(cfg)
    wavelengths, x, y, phasors = field_maps(problem, binary, beta=beta)
    np.savez_compressed(
        directory / "field_maps.npz",
        wavelengths_nm=wavelengths,
        x_um=x,
        y_um=y,
        ez_phasors=phasors,
        fdtd_resolution_nm=cfg.resolution_nm,
        visualization_spacing_nm=20,
        temporal_stride=problem.sampling_stride,
    )
    intensity = abs(phasors) ** 2
    mask = np.asarray(problem.topology.region_mask)
    nx = round(cfg.design_width_um * 1e-6 / cfg.dx)
    ny = round(cfg.design_height_um * 1e-6 / cfg.dx)
    material = binary[mask].reshape(ny, nx)
    xc = (np.arange(nx) + 0.5) * cfg.dx / 1e-6 - cfg.design_width_um / 2
    yc = (
        (np.arange(ny) + 0.5) * cfg.dx / 1e-6
        + cfg.layer_center_y_um
        - cfg.design_height_um / 2
    )
    fig, axes = plt.subplots(1, 5, figsize=(13, 4), layout="constrained", sharey=True)
    for k, ax in enumerate(axes):
        value = intensity[k] / np.max(intensity[k])
        im = ax.imshow(
            value,
            origin="lower",
            extent=(x[0], x[-1], y[0], y[-1]),
            aspect="equal",
            vmin=0,
            vmax=1,
            cmap="inferno",
        )
        ax.contour(
            xc, yc, material, levels=[0.5], colors="white", linewidths=0.3, alpha=0.65
        )
        ax.axhline(
            cfg.layer_center_y_um + cfg.design_height_um / 2,
            color="white",
            lw=0.5,
            alpha=0.6,
        )
        ax.plot(0, cfg.focal_y_um, "+", color="cyan", ms=5)
        ax.set(title=f"{wavelengths[k]} nm", xlabel="x (µm)")
    axes[0].set_ylabel("y (µm)")
    fig.colorbar(im, ax=axes, label="Normalized |Ez|²", shrink=0.65)
    fig.suptitle("Optimized binary metalens: spectral field-intensity maps")
    fig.savefig(directory / "field_maps.png", dpi=180)
    plt.close(fig)
    return directory / "field_maps.png"


if __name__ == "__main__":
    print(save_maps(), flush=True)
