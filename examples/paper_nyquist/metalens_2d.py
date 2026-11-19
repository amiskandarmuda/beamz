"""Main-text visible metalens optimization reconstruction (not S2 timing).

The optimization objective uses the documented S5 point integral as the
reconstruction of the main text's broadband time-domain focusing functional.
Unknown optimizer/source/placement choices are explicit and audited separately.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

import beamz as bz
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem, TopologySpec

from .metalens_s2 import build_simulation
from .parameters import TIME_UNIT, A, S2Config, gaussian_current


@dataclass(frozen=True)
class MetalensConfig:
    seed: int
    layer_center_y_um: float
    resolution_nm: float = 10.0
    source_span_um: float = 5.2
    pml_um: float = 0.7
    core_width_um: float = 5.2
    core_height_um: float = 4.0
    design_width_um: float = 5.0
    design_height_um: float = 0.2
    numerical_aperture: float = 0.6
    source_y_um: float = -1.85
    frequency_c_over_a: float = 1.714286
    frequency_width_c_over_a: float = 0.571429
    cutoff: float = 5.0
    time_steps: int = 6000
    source_profile: str = "sinc_hamming"
    source_duration_fs: float = 100.0
    excitation_wavelengths_nm: tuple[float, float] = (490.0, 710.0)

    @property
    def dx(self):
        return self.resolution_nm * 1e-9

    @property
    def dt(self):
        return 0.02335e-15 * self.resolution_nm / 10

    @property
    def dtau(self):
        return self.dt / TIME_UNIT

    @property
    def courant(self):
        return bz.LIGHT_SPEED * self.dt / self.dx

    @property
    def width(self):
        return (self.core_width_um + 2 * self.pml_um) * A

    @property
    def height(self):
        return (self.core_height_um + 2 * self.pml_um) * A

    @property
    def focal_distance_um(self):
        return self.design_width_um / 2 * np.sqrt(self.numerical_aperture**-2 - 1)

    @property
    def focal_y_um(self):
        return (
            self.layer_center_y_um + self.design_height_um / 2 + self.focal_distance_um
        )

    def source_waveform(self, steps):
        if self.source_profile == "gaussian":
            return gaussian_current(self, steps)
        # Cited 2025 incident-pulse construction: a real bandpass sinc modulated by a Hamming window.
        # 490–710 nm is an explicit guard band around the 500–700 nm target.
        low_nm, high_nm = self.excitation_wavelengths_nm
        f_low, f_high = A / (high_nm * 1e-9), A / (low_nm * 1e-9)
        center_frequency = 0.5 * (f_low + f_high)
        width = f_high - f_low
        duration = self.source_duration_fs * 1e-15 / TIME_UNIT
        t = (np.arange(steps) + 0.5) * self.dtau
        active = (t > 0) & (t < duration)
        envelope = np.sinc(width * (t - duration / 2))
        window = 0.54 - 0.46 * np.cos(2 * np.pi * t / duration)
        return np.where(
            active, envelope * window * np.cos(2 * np.pi * center_frequency * t), 0
        ).astype(np.float32)

    def validate(self):
        if self.source_profile not in ("gaussian", "sinc_hamming"):
            raise ValueError("Unknown source profile.")
        if self.source_duration_fs <= 0:
            raise ValueError("A positive source duration is required.")
        if not 0 < self.numerical_aperture < 1:
            raise ValueError("NA must be between zero and one.")
        S2Config(
            seed=self.seed,
            layer_center_y_um=self.layer_center_y_um,
            source_span_um=self.source_span_um,
            resolution_nm=self.resolution_nm,
            courant=self.courant,
            core_width_um=self.core_width_um,
            core_height_um=self.core_height_um,
            pml_um=self.pml_um,
            design_width_um=self.design_width_um,
            design_height_um=self.design_height_um,
            focal_distance_um=self.focal_distance_um,
            source_y_um=self.source_y_um,
        ).validate()


def build_problem(config, *, backend="time", stride="auto"):
    sim = build_simulation(config, config.time_steps)
    grid = sim.compile(backend="jax").grid
    y, x = (np.indices(grid.material_grid.shape) + 0.5) * config.dx / A
    x -= config.width / (2 * A)
    y -= config.height / (2 * A)
    mask = (abs(x) < config.design_width_um / 2) & (
        abs(y - config.layer_center_y_um) < config.design_height_um / 2
    )
    topology = TopologySpec(
        design=sim.design,
        region_mask=mask,
        resolution=config.dx,
        eps_min=1,
        eps_max=6,
        projection_type="heaviside",
        projection_eta=0.5,
        filter_radius=0,
    )
    options = (
        {}
        if backend != "time"
        else dict(
            sampling_stride=stride,
            sampling_max_frequency=bz.LIGHT_SPEED / (490e-9),
            sampling_safety_factor=1.0,
            overlap_form="field",
        )
    )
    # Time-unit conversion only: no spatial window or incident normalization.
    objective = (0.5 / TIME_UNIT) * TimeIntegratedIntensity("focus", (1.0,))
    problem = TopologyProblem(
        sim, topology, objective, gradient_backend=backend, **options
    )
    rho = np.zeros(mask.shape, dtype=np.float32)
    rng = np.random.default_rng(config.seed)
    # Independent cell controls; x reflection fixes the illumination/focus symmetry.
    rho[mask] = rng.uniform(size=np.count_nonzero(mask))
    rho = np.where(mask, np.where(x < 0, rho, rho[:, ::-1]), 0).astype(np.float32)
    problem._example_config = config
    return problem, rho


def first_minimum_window(x, intensity):
    """Nearest local minima around the on-axis point; fail rather than invent a width."""
    x = np.asarray(x)
    intensity = np.asarray(intensity)
    minima = find_peaks(-intensity)[0]
    left = minima[x[minima] < 0]
    right = minima[x[minima] > 0]
    if not len(left) or not len(right):
        raise ValueError("No first minima on both sides of the optical axis.")
    return int(left[-1]), int(right[0])


def evaluate_spectrum(problem, density, *, beta, wavelengths_nm=None, steps=None):
    """Incident-normalized signed Poynting flux within first focal minima.

    The incident denominator is an independent air-only run through the 5 µm
    lens aperture. This evaluates focusing efficiency, not the optimizer's point
    integral. No per-frequency clipping or peak normalization enters this ratio.
    """
    config = problem._example_config
    wavelengths = (
        np.linspace(500, 700, 41)
        if wavelengths_nm is None
        else np.asarray(wavelengths_nm, dtype=float)
    )
    frequencies = bz.LIGHT_SPEED / (wavelengths * 1e-9)
    center_x = config.width / 2
    focus_y = (config.height / (2 * A) + config.focal_y_um) * A
    incident_y = (config.height / (2 * A) + config.source_y_um + 0.1) * A
    monitors = [
        bz.FieldMonitor(
            center=(center_x, y, 0),
            size=(config.design_width_um * A, 0, 0),
            fields=("Ez", "Hx"),
            freqs=frequencies,
            name=name,
        )
        for name, y in (("focal_plane", focus_y), ("incident", incident_y))
    ]
    count = config.time_steps if steps is None else steps
    empty = build_simulation(config, count, monitors=monitors)
    air_solver = empty.differentiable(backend="jax")
    empty_state = air_solver()
    incident = np.asarray(
        air_solver.monitor_flux(empty_state, "incident")
        * air_solver._monitor("incident").normal_sign,
        dtype=np.float64,
    )
    device = problem.material_simulation(density, beta=beta).updated_copy(
        time=empty.time,
        sources=empty.sources,
        monitors=monitors,
    )
    solver = device.differentiable(backend="jax")
    state = solver()
    fields = np.asarray(solver.monitor_fields(state, "focal_plane"))
    spec = solver._monitor("focal_plane")
    # Sampling coordinates come from the SAME compiled Ez interpolation as fields.
    shape = solver.program.grid.eps_z.shape
    indices = np.asarray(spec.dft_flat_idx[2])
    weights = np.asarray(spec.dft_weights[2])
    x = np.sum(
        (indices % shape[1]) * weights, axis=-1
    ) * config.dx / A - config.width / (2 * A)
    intensity = abs(fields[2]) ** 2
    flux = 0.5 * np.real(fields[2] * np.conj(fields[3]))
    measure = np.asarray(spec.integration_weights)
    if measure.size != len(x):
        measure = np.full(len(x), spec.power_scale)
    if np.any(incident <= 0) or not np.isfinite(incident).all():
        raise FloatingPointError("Incident spectrum must be finite and positive.")
    efficiencies, windows, valid = [], [], []
    for i in range(len(wavelengths)):
        try:
            lo, hi = first_minimum_window(x, intensity[i])
            efficiencies.append(
                float(np.sum(flux[i, lo : hi + 1] * measure[lo : hi + 1]) / incident[i])
            )
            windows.append([float(x[lo]), float(x[hi])])
            valid.append(True)
        except ValueError:
            efficiencies.append(None)
            windows.append(None)
            valid.append(False)
    return dict(
        wavelengths_nm=wavelengths.tolist(),
        focusing_efficiency=efficiencies,
        first_minimum_bounds_um=windows,
        valid=valid,
        incident_flux=incident.tolist(),
        x_um=x.tolist(),
        focal_intensity=intensity.tolist(),
        metric="signed focal-plane Poynting flux between first on-axis minima / air-only incident aperture flux",
    )
