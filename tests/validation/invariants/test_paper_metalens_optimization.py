"""Main-text device settings, projected gradients and physical spectral metrics."""

import numpy as np
import pytest

from examples.paper_nyquist.metalens_2d import (
    MetalensConfig,
    build_problem,
    evaluate_spectrum,
    first_minimum_window,
)

pytestmark = pytest.mark.optimization


def test_main_profile_does_not_use_s2_timestep_or_control_grid():
    cfg = MetalensConfig(seed=0, layer_center_y_um=-1.5)
    problem, density = build_problem(cfg)
    mask = np.asarray(problem.topology.region_mask)
    assert cfg.dt == pytest.approx(0.02335e-15)
    assert cfg.time_steps == 6000
    assert cfg.focal_distance_um == pytest.approx(10 / 3)
    assert np.count_nonzero(mask) == 10000
    assert problem.sampling_stride == 34
    assert problem.topology.projection_type == "heaviside"
    np.testing.assert_array_equal(density, density[:, ::-1])
    assert np.all(density[~mask] == 0)


def test_first_minima_are_measured_not_a_fixed_focal_window():
    x = np.linspace(-2, 2, 801)
    profile = np.sinc(x / 0.4) ** 2
    left, right = first_minimum_window(x, profile)
    np.testing.assert_allclose([x[left], x[right]], [-0.4, 0.4], atol=0.005)
    with pytest.raises(ValueError, match="No first minima"):
        first_minimum_window(x, np.exp(-x * x))


def test_projected_nyquist_gradient_matches_ad_and_directional_difference():
    cfg = MetalensConfig(
        seed=0, layer_center_y_um=-1.5, resolution_nm=50, time_steps=1500
    )
    sampled, rho = build_problem(cfg)
    reference, _ = build_problem(cfg, backend="autodiff")
    value, gradient = sampled.value_and_grad(rho, beta=4)
    ad_value, ad_gradient = reference.value_and_grad(rho, beta=4)
    np.testing.assert_allclose(value, ad_value, rtol=2e-6)
    error = np.linalg.norm(
        (gradient - ad_gradient).astype(np.float64)
    ) / np.linalg.norm(ad_gradient.astype(np.float64))
    assert error < 0.005
    direction = np.where(sampled.topology.region_mask, gradient, 0)
    direction = 0.5 * (direction + direction[:, ::-1])
    direction /= np.max(abs(direction))
    step = 1e-3
    assert np.min(rho + step * direction) >= 0 and np.max(rho + step * direction) <= 1
    fd = (
        sampled.value(rho + step * direction, beta=4)
        - sampled.value(rho - step * direction, beta=4)
    ) / (2 * step)
    np.testing.assert_allclose(
        fd, np.sum(gradient.astype(np.float64) * direction), rtol=0.005
    )


def test_broadband_efficiency_uses_positive_incident_flux_and_symmetric_profiles():
    cfg = MetalensConfig(
        seed=0, layer_center_y_um=-1.5, resolution_nm=50, time_steps=1500
    )
    problem, rho = build_problem(cfg)
    spectrum = evaluate_spectrum(problem, rho, beta=1, wavelengths_nm=[500, 600, 700])
    assert np.all(np.array(spectrum["incident_flux"]) > 0)
    assert all(spectrum["valid"])
    assert np.isfinite(spectrum["focusing_efficiency"]).all()
    profiles = np.array(spectrum["focal_intensity"])
    # Floating-point Yee interpolation retains mirror symmetry at the focal line.
    np.testing.assert_allclose(
        profiles, profiles[:, ::-1], rtol=3e-4, atol=np.max(profiles) * 2e-5
    )


def test_main_source_covers_the_target_band_instead_of_s2_gaussian_weighting():
    cfg = MetalensConfig(seed=0, layer_center_y_um=-1.5)
    assert cfg.source_profile == "sinc_hamming"
    wave = cfg.source_waveform(cfg.time_steps).astype(np.float64)
    time = (np.arange(cfg.time_steps) + 0.5) * cfg.dt
    frequency = 299792458.0 / (np.array([500, 550, 600, 650, 700]) * 1e-9)
    phasors = np.sum(
        wave[None, :] * np.exp(-2j * np.pi * frequency[:, None] * time), axis=-1
    )
    power = abs(phasors) ** 2
    assert np.min(power) / np.max(power) > 0.6
    assert np.all(wave[time > cfg.source_duration_fs * 1e-15] == 0)


def test_online_field_maps_match_full_cadence_without_storing_a_history():
    from examples.paper_nyquist.field_maps_metalens_2d import field_maps

    cfg = MetalensConfig(
        seed=0, layer_center_y_um=-1.5, resolution_nm=50, time_steps=1500
    )
    problem, density = build_problem(cfg)
    wavelengths, x, y, sampled = field_maps(problem, density, beta=1)
    _, _, _, reference = field_maps(problem, density, beta=1, temporal_stride=1)
    assert sampled.shape == (5, len(y), len(x))
    np.testing.assert_array_equal(wavelengths, [500, 550, 600, 650, 700])
    assert np.isfinite(sampled).all()
    assert np.linalg.norm(sampled - reference) / np.linalg.norm(reference) < 0.002
