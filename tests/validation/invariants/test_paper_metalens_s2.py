"""Documented supplementary S2 settings and small fixed-design checks."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import beamz as bz
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem
from examples.paper_nyquist.metalens_s2 import (
    TIME_UNIT,
    S2Config,
    build_case,
    gaussian_current,
    symmetric_controls,
)

pytestmark = pytest.mark.optimization


def test_s2_published_constants_and_seed_symmetry():
    cfg = S2Config(seed=0, layer_center_y_um=-1.5)
    assert cfg.control_shape_yx == (15, 501)
    assert cfg.dtau == pytest.approx(0.005)
    assert cfg.width == pytest.approx(6.6e-6)
    assert cfg.height == pytest.approx(5.4e-6)
    assert cfg.focal_y_um == pytest.approx(1.93)
    controls = symmetric_controls(cfg)
    np.testing.assert_array_equal(controls, controls[:, ::-1])
    np.testing.assert_array_equal(controls, symmetric_controls(cfg))
    assert not np.array_equal(controls, symmetric_controls(replace(cfg, seed=1)))
    sigma = 1 / cfg.frequency_width_c_over_a
    assert 2 * cfg.cutoff * sigma == pytest.approx(17.5, rel=1e-6)
    current = gaussian_current(cfg, 5000)
    assert np.all(current[int(np.ceil(17.5 / cfg.dtau)) + 1 :] == 0)
    assert 0.99 < np.max(current) < 1.01


def test_point_recorder_interpolates_linear_field():
    dx = 0.1e-6
    sim = bz.Simulation(
        design=bz.Design(width=4e-6, height=4e-6, material=bz.Material(permittivity=1)),
        resolution=dx,
        run_time=1e-15,
        monitors=[
            bz.FieldRecorder(
                ("Ez",),
                interval=1,
                name="point",
                center=(1.23e-6, 2.34e-6, 0),
                size=(0, 0, 0),
            )
        ],
    )
    state = sim.initial_state()
    y, x = np.indices(state.ez.shape)
    state = state._replace(
        ez=jnp.asarray(3 * x * dx / 1e-6 + 2 * y * dx / 1e-6, dtype=jnp.float32)
    )
    result = sim.advance(state=state, num_steps=1, backend="jax", performance=False)
    np.testing.assert_allclose(
        np.asarray(result.state.recorded_fields[0])[0], 8.37, rtol=1e-6
    )


def test_nodal_control_grid_and_raw_point_objective():
    cfg = S2Config(seed=0, layer_center_y_um=-1.5, resolution_nm=50)
    manual, controls = build_case(cfg, backend="time", stride=4, horizon_a_over_c=35)
    auto, _ = build_case(cfg, backend="autodiff", stride=1, horizon_a_over_c=35)
    # The 501x15 parameters are not collapsed onto a different cell grid.
    assert controls.shape == (15, 501)
    e = manual._yee_permittivity(jnp.full(controls.shape, 0.5), 1.0)[2]
    np.testing.assert_allclose(
        np.asarray(e).ravel()[np.asarray(manual._node_flat)], 3.5
    )
    np.testing.assert_array_equal(np.asarray(e), np.asarray(e)[:, ::-1])
    value, expected = auto.value_and_grad(controls)
    actual_value, actual = manual.value_and_grad(controls)
    assert np.isfinite(value / TIME_UNIT) and value > 0
    np.testing.assert_allclose(actual_value, value, rtol=3e-6)
    assert (
        np.linalg.norm(actual.astype(float) - expected.astype(float))
        / np.linalg.norm(expected.astype(float))
        < 0.005
    )
    # S5 is a RAW point integral, including its 1/2 factor.
    state = auto._simulate(auto._density(controls), auto._beta(1.0))
    trace = np.asarray(state.recorded_fields[0], dtype=float).ravel()
    np.testing.assert_allclose(value, 0.5 * np.sum(trace**2) * cfg.dt, rtol=3e-6)
    assert trace.size == auto.program.config.num_steps
    assert manual.gradient_diagnostics["dft_frequencies"] == 0


def test_fixed_current_cannot_overlap_design():
    cfg = S2Config(seed=0, layer_center_y_um=-1.5, resolution_nm=50)
    problem, _ = build_case(cfg, horizon_a_over_c=35, stride=4)
    source = problem.simulation.sources[0]
    y = int(round((cfg.layer_center_y_um + cfg.height / 2e-6) * 1e-6 / cfg.dx))
    bad = source.updated_copy(index=(slice(y, y + 1), source.index[1]))
    sim = problem.simulation.updated_copy(sources=[bad])
    with pytest.raises(ValueError, match="injection supports"):
        TopologyProblem(
            sim, problem.topology, problem.objective, gradient_backend="time"
        )


def test_raw_integral_is_optional_normalization():
    cfg = S2Config(seed=0, layer_center_y_um=-1.5, resolution_nm=50)
    raw, controls = build_case(cfg, backend="autodiff", stride=1, horizon_a_over_c=35)
    # A unit reference retains the raw integral; no empty run is implicit.
    equivalent = 0.5 * TimeIntegratedIntensity("focus", (1.0,), reference_integral=1.0)
    other = TopologyProblem(raw.simulation, raw.topology, equivalent)
    assert equivalent.terms[0].reference_integral == 1.0
    assert raw.objective.terms[0].reference_integral is None
    # Material maps differ in this ordinary cell-grid problem, so compare the
    # bound objectives on the SAME recorded state instead of different devices.
    state = raw._simulate(raw._density(controls), raw._beta(1.0))
    reduced = equivalent.bind(other._binding_results, raw.program)
    np.testing.assert_allclose(float(reduced(state)), raw.value(controls), rtol=3e-6)
