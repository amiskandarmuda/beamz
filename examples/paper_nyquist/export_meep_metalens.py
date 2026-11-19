"""Export the saved binary device and source without optimizing again."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .metalens_2d import MetalensConfig
from .parameters import TIME_UNIT


def export(directory=Path("examples/paper_nyquist/main_text_results")):
    report = json.loads((directory / "optimization.json").read_text())
    spectrum = json.loads((directory / "spectrum.json").read_text())
    cfg = MetalensConfig(**report["configuration"])
    with np.load(directory / "design.npz") as data:
        bitmap = data["binary_density"][data["mask"]].reshape(20, 500).astype(np.uint8)
    protocol = dict(
        configuration=report["configuration"],
        dtau=cfg.dtau,
        courant=cfg.courant,
        cell_size_um=[cfg.width / 1e-6, cfg.height / 1e-6],
        focal_y_um=cfg.focal_y_um,
        incident_y_um=cfg.source_y_um + 0.1,
        binary_sha256=hashlib.sha256(bitmap.tobytes()).hexdigest(),
        source_current_sha256=hashlib.sha256(
            cfg.source_waveform(cfg.time_steps).tobytes()
        ).hexdigest(),
        reference_aperture_um=cfg.design_width_um,
        time_unit_seconds=TIME_UNIT,
        geometry_representation="exact binary cell rectangles; Meep native subpixel averaging",
    )
    (directory / "meep_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    np.savez_compressed(
        directory / "meep_input.npz",
        bitmap_yx=bitmap,
        current=cfg.source_waveform(cfg.time_steps),
        current_times_tau=(np.arange(cfg.time_steps) + 0.5) * cfg.dtau,
        wavelengths_nm=spectrum["wavelengths_nm"],
        comparison_x_um=spectrum["x_um"],
        beamz_first_minima_um=spectrum["first_minimum_bounds_um"],
    )
    print(directory / "meep_protocol.json")


if __name__ == "__main__":
    export()
