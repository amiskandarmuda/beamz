"""Published S2 parameters and explicit reconstruction inputs; NumPy only."""

from dataclasses import dataclass

import numpy as np

A = 1e-6
TIME_UNIT = A / 299792458.0


@dataclass(frozen=True)
class S2Config:
    seed: int
    layer_center_y_um: float
    source_span_um: float = 5.2
    resolution_nm: float = 10.0
    core_width_um: float = 5.2
    core_height_um: float = 4.0
    pml_um: float = 0.7
    design_width_um: float = 5.0
    design_height_um: float = 0.2
    focal_distance_um: float = 3.33
    source_y_um: float = -1.85
    courant: float = 0.5
    frequency_c_over_a: float = 1.714286
    frequency_width_c_over_a: float = 0.571429
    cutoff: float = 5.0
    minimum_time_a_over_c: float = 67.5
    maximum_time_a_over_c: float = 2000.0
    decay_window_a_over_c: float = 10.0
    decay_energy_ratio: float = 1e-4
    control_shape_yx: tuple[int, int] = (15, 501)

    @property
    def dx(self):
        return self.resolution_nm * 1e-9

    @property
    def dtau(self):
        return self.courant * self.dx / A

    @property
    def dt(self):
        return self.dtau * TIME_UNIT

    @property
    def width(self):
        return (self.core_width_um + 2 * self.pml_um) * A

    @property
    def height(self):
        return (self.core_height_um + 2 * self.pml_um) * A

    @property
    def focal_y_um(self):
        return (
            self.layer_center_y_um + self.design_height_um / 2 + self.focal_distance_um
        )

    def validate(self):
        if (
            self.resolution_nm <= 0
            or self.courant <= 0
            or self.courant > 1 / np.sqrt(2)
        ):
            raise ValueError("Invalid spatial/time resolution.")
        if (
            self.source_y_um + 2 * self.resolution_nm / 1000
            >= self.layer_center_y_um - self.design_height_um / 2
        ):
            raise ValueError(
                "Keep the fixed line source below the design with sampling clearance."
            )
        if (
            self.focal_y_um >= self.core_height_um / 2
            or self.focal_y_um <= -self.core_height_um / 2
        ):
            raise ValueError(
                "The focal point must lie in the physical region outside PML."
            )
        if not 0 < self.source_span_um <= self.core_width_um:
            raise ValueError("The current line must fit the physical aperture.")
        for length in (self.width, self.height):
            if not np.isclose(length / self.dx, round(length / self.dx), atol=1e-7):
                raise ValueError("Computational domain must tile the chosen mesh.")


def symmetric_controls(config):
    """Explicit reconstruction choice: PCG64 uniform [0,1], mirrored in x."""
    ny, nx = config.control_shape_yx
    half = (
        np.random.default_rng(config.seed)
        .uniform(size=(ny, (nx + 1) // 2))
        .astype(np.float32)
    )
    return np.concatenate((half, half[:, : nx // 2][:, ::-1]), axis=1)


def gaussian_current(config, steps):
    """Real Gaussian current for Meep 1.30.0's default non-integrated source.

    Derived from its Gaussian dipole envelope: sigma=1/fwidth, peak=cutoff*sigma,
    p(tau)=Gaussian(tau)*sin(2*pi*fc*(tau-peak))/(2*pi*fc). The electric source
    samples the forward dipole difference at tau_n+dtau/2 (Meep step.cpp/meep.hpp).
    This is not an uncorrected Gaussian cosine pulse.
    """
    sigma = 1 / config.frequency_width_c_over_a
    peak = config.cutoff * sigma
    cutoff = float(np.float32(peak))
    omega = 2 * np.pi * config.frequency_c_over_a

    def dipole(t):
        q = t - peak
        return np.where(
            np.asarray(abs(q), dtype=np.float32) <= cutoff,
            np.exp(-0.5 * (q / sigma) ** 2) * np.sin(omega * q) / omega,
            0.0,
        )

    t = (np.arange(steps, dtype=float) + 0.5) * config.dtau
    return ((dipole(t + config.dtau) - dipole(t)) / config.dtau).astype(np.float32)
