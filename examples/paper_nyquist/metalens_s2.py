"""Documented reconstruction of arXiv:2607.08159v3 supplementary S2.

This is the fixed-random-design runtime benchmark, not the optimized Figure 4
layout. Seed and absolute layer position are explicit reconstruction inputs.
The private adapter preserves the 501 x 15 material grid on the TM Ez supports.
It supports value/gradient and ordinary forward evaluation, not optimizer/export.
"""

import hashlib
from dataclasses import asdict

import jax.numpy as jnp
import numpy as np

import beamz as bz
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem, TopologySpec
from beamz.optimization._validation import check_density

if __package__:
    from .parameters import TIME_UNIT as TIME_UNIT
    from .parameters import A, gaussian_current, symmetric_controls
    from .parameters import S2Config as S2Config
else:
    from parameters import TIME_UNIT as TIME_UNIT
    from parameters import A, gaussian_current, symmetric_controls
    from parameters import S2Config as S2Config


def _bilinear_plan(x, y, config):
    """Nodal control interpolation on actual physical Yee or cell positions."""
    nx, ny = config.control_shape_yx[::-1]
    u = np.clip((x / config.design_width_um + 0.5) * (nx - 1), 0, nx - 1)
    v = np.clip(
        ((y - config.layer_center_y_um) / config.design_height_um + 0.5) * (ny - 1),
        0,
        ny - 1,
    )
    u = np.where(abs(u - np.rint(u)) < 1e-10, np.rint(u), u)
    v = np.where(abs(v - np.rint(v)) < 1e-10, np.rint(v), v)
    i = np.floor(u).astype(int)
    j = np.floor(v).astype(int)
    ax = u - i
    ay = v - j
    indices = np.stack(
        (
            j * nx + i,
            j * nx + np.minimum(i + 1, nx - 1),
            np.minimum(j + 1, ny - 1) * nx + i,
            np.minimum(j + 1, ny - 1) * nx + np.minimum(i + 1, nx - 1),
        ),
        axis=-1,
    )
    weights = np.stack(
        ((1 - ay) * (1 - ax), (1 - ay) * ax, ay * (1 - ax), ay * ax), axis=-1
    )
    return jnp.asarray(indices), jnp.asarray(weights, dtype=jnp.float32)


class MaterialGridBenchmark(TopologyProblem):
    """Example-only nodal material adapter for fixed-design benchmark checks.

    It overrides the internal material/parameter hooks to keep the published
    501x15 controls, rather than reparameterizing them as 500x20 FDTD cells.
    The TM design directly supplies epsilon_z at the Yee nodes. No extra cell
    averaging is applied. Meep's interface/PML discretization remains distinct.
    """

    def __init__(self, sim, config, objective, **kwargs):
        self.paper_config = config
        grid = sim.compile(backend="jax").grid
        self.control_shape = config.control_shape_yx
        ny, nx = grid.material_grid.shape
        y, x = np.indices((ny, nx), dtype=float)
        xc = (x + 0.5) * config.dx / A - config.width / (2 * A)
        yc = (y + 0.5) * config.dx / A - config.height / (2 * A)
        mask = (abs(xc) < config.design_width_um / 2) & (
            abs(yc - config.layer_center_y_um) < config.design_height_um / 2
        )
        self._cell_flat = jnp.asarray(np.flatnonzero(mask))
        self._cell_plan = _bilinear_plan(xc[mask], yc[mask], config)
        ey, ex = np.indices(grid.eps_z.shape, dtype=float)
        ex = ex * config.dx / A - config.width / (2 * A)
        ey = ey * config.dx / A - config.height / (2 * A)
        inside = (abs(ex) <= config.design_width_um / 2 + 1e-10) & (
            abs(ey - config.layer_center_y_um) <= config.design_height_um / 2 + 1e-10
        )
        self._node_flat = jnp.asarray(np.flatnonzero(inside))
        self._node_plan = _bilinear_plan(ex[inside], ey[inside], config)
        topology = TopologySpec(
            design=sim.design,
            region_mask=mask,
            resolution=config.dx,
            eps_min=1,
            eps_max=6,
            filter_radius=0,
            projection_type="identity",
        )
        super().__init__(sim, topology, objective, **kwargs)
        self.fingerprint = hashlib.sha256(
            (
                self.fingerprint + repr(asdict(config)) + "nodal-material-grid-v1"
            ).encode()
        ).hexdigest()

    @staticmethod
    def _sample(controls, plan):
        indices, weights = plan
        return jnp.sum(controls.ravel()[indices] * weights, axis=-1)

    def _density(self, controls):
        values = np.asarray(controls, dtype=np.float32)
        check_density(values, self.control_shape)
        return jnp.asarray(values)

    def _permittivity(self, controls, beta):
        del beta
        values = jnp.ones(self.program.grid.material_grid.shape, dtype=jnp.float32)
        return (
            values.ravel()
            .at[self._cell_flat]
            .set(1 + 5 * self._sample(controls, self._cell_plan))
            .reshape(values.shape)
        )

    def _yee_permittivity(self, controls, beta):
        del beta
        grid = self.program.grid
        ez = jnp.ones(grid.eps_z.shape, dtype=jnp.float32)
        ez = (
            ez.ravel()
            .at[self._node_flat]
            .set(1 + 5 * self._sample(controls, self._node_plan))
            .reshape(ez.shape)
        )
        return jnp.ones_like(grid.eps_x), jnp.ones_like(grid.eps_y), ez

    def run(self, *args, **kwargs):
        raise NotImplementedError(
            "This fixed-design paper adapter supports value/gradient and forward checks, not the cell-grid optimizer/export API."
        )


def build_simulation(config, steps, *, monitors=None):
    """Shared electric-sheet source and physical geometry, without a material map."""
    config.validate()
    recorder = bz.FieldRecorder(
        ("Ez",),
        interval=1,
        name="focus",
        center=(config.width / 2, (config.focal_y_um + config.height / (2 * A)) * A, 0),
        size=(0, 0, 0),
    )
    empty = bz.Simulation(
        design=bz.Design(
            width=config.width,
            height=config.height,
            material=bz.Material(permittivity=1),
        ),
        polarization="tm",
        resolution=config.dx,
        time=np.arange(steps) * config.dt,
        sources=[],
        monitors=[recorder] if monitors is None else monitors,
        boundaries=[bz.PML(thickness=config.pml_um * A, formulation="cpml")],
        normalize_source=None,
    )
    grid = empty.compile(backend="jax").grid
    yp = (config.source_y_um + config.height / (2 * A)) * A / config.dx
    y0 = int(np.floor(yp + 1e-10))
    fy = yp - y0
    if abs(fy) < 1e-9:
        fy = 0.0
    xs = (config.width / (2 * A) - config.source_span_um / 2) * A / config.dx
    xe = (config.width / (2 * A) + config.source_span_um / 2) * A / config.dx
    x0, x1 = int(round(xs)), int(round(xe))
    if not np.allclose((xs, xe), (x0, x1), atol=1e-8):
        raise ValueError("The source span must align with transverse Yee nodes.")
    transverse = np.ones(x1 - x0 + 1, dtype=np.float32)
    transverse[[0, -1]] = 0.5
    normal = np.asarray([1 - fy, fy] if fy else [1.0], dtype=np.float32)
    # Unit Meep sheet-current amplitude: dimensionless dtau/dy, with SI H basis.
    coeff = -config.courant * normal[:, None] * transverse[None, :]
    source = bz.CustomSource(
        component="Ez",
        timing="e",
        index=(slice(y0, y0 + len(normal)), slice(x0, x1 + 1)),
        coeff=coeff,
        waveform=(
            config.source_waveform(steps)
            if hasattr(config, "source_waveform")
            else gaussian_current(config, steps)
        ),
        target_shape=grid.eps_z.shape,
    )
    sim = empty.updated_copy(sources=[source])
    return sim


def build_case(
    config,
    *,
    steps=None,
    horizon_a_over_c=None,
    backend="time",
    stride=24,
    overlap="increment",
    checkpoint_interval=32,
):
    config.validate()
    if steps is None:
        horizon = (
            config.minimum_time_a_over_c
            if horizon_a_over_c is None
            else horizon_a_over_c
        )
        steps = int(round(horizon / config.dtau))
    if steps < 1:
        raise ValueError("A positive simulation step count is required.")
    sim = build_simulation(config, steps)
    # Exact SI form of S5. Divide reported values/gradients by TIME_UNIT for a/c units.
    objective = 0.5 * TimeIntegratedIntensity("focus", (1.0,), reference_integral=None)
    problem = MaterialGridBenchmark(
        sim,
        config,
        objective,
        gradient_backend=backend,
        sampling_stride=stride,
        overlap_form=overlap,
        checkpoint_interval=checkpoint_interval,
    )
    return problem, symmetric_controls(config)


def select_horizon(config, controls):
    """Focal |Ez|² window decay with the published floor/cap, then freeze T.

    Check strictly after each 10 a/c window, as in Meep 1.30.0. The gradient
    comparisons use the selected baseline horizon; stopping time is not differentiated.
    """
    problem, _ = build_case(
        config,
        horizon_a_over_c=config.maximum_time_a_over_c,
        backend="autodiff",
        stride=1,
    )
    sim = problem.material_simulation(controls)
    window = int(round(config.decay_window_a_over_c / config.dtau)) + 1
    state = None
    peak = 0.0
    history = []
    complete = False
    while state is None or int(state.current_step) < sim.num_steps:
        start = 0 if state is None else int(state.current_step)
        count = min(window, sim.num_steps - start)
        run = sim.advance(
            state=state,
            num_steps=count,
            backend="jax",
            performance=False,
            donate_state=True,
        )
        state = run.state
        trace = np.asarray(
            state.recorded_fields[0][start : start + count], dtype=np.float64
        ).ravel()
        local = float(np.max(trace**2))
        peak = max(peak, local)
        now = int(state.current_step) * config.dtau
        ratio = local / peak if peak else None
        history.append(
            dict(time_a_over_c=now, window_peak=local, global_peak=peak, ratio=ratio)
        )
        if (
            now >= config.minimum_time_a_over_c
            and peak > 0
            and ratio <= config.decay_energy_ratio
        ):
            complete = True
            break
    return int(state.current_step), dict(
        decayed=complete, checks=history, steps=int(state.current_step)
    )
