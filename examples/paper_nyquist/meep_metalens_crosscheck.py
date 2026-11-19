"""Run actual PyMeep on the exact exported binary geometry; no BeamZ imports.

Run with the existing conda PyMeep interpreter after export_meep_metalens.
Each contiguous horizontal run of solid 10 nm cells becomes a physical block.
No MaterialGrid interpolation or density re-optimization is introduced.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np


def run(directory, *, steps_multiplier=1, averaging=True):
    protocol = json.loads((directory / "meep_protocol.json").read_text())
    cfg = protocol["configuration"]
    data = np.load(directory / "meep_input.npz")
    bitmap = data["bitmap_yx"]
    wavelengths = data["wavelengths_nm"]
    frequency = 1000 / wavelengths
    comparison_x = data["comparison_x_um"]
    dx = cfg["resolution_nm"] / 1000
    current = data["current"].astype(float)
    times = data["current_times_tau"]
    dt = protocol["dtau"]
    source_times = []
    source_checks = dict(half_step_calls=0, max_sample_error=0.0)
    assert hashlib.sha256(bitmap.tobytes()).hexdigest() == protocol["binary_sha256"]
    assert (
        hashlib.sha256(data["current"].tobytes()).hexdigest()
        == protocol["source_current_sha256"]
    )

    def waveform(t):
        if len(source_times) < 12:
            source_times.append(float(t))
        value = float(np.interp(t, times, current, left=0, right=0))
        index = round(t / dt - 0.5)
        if 0 <= index < len(current) and abs(t / dt - 0.5 - index) < 1e-7:
            source_checks["half_step_calls"] += 1
            source_checks["max_sample_error"] = max(
                source_checks["max_sample_error"], abs(value - current[index])
            )
        return value

    geometry = []
    for j, row in enumerate(bitmap):
        edges = np.diff(np.r_[0, row, 0].astype(int))
        for lo, hi in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        ):
            geometry.append(
                mp.Block(
                    center=mp.Vector3(
                        -cfg["design_width_um"] / 2 + (lo + hi) * dx / 2,
                        cfg["layer_center_y_um"]
                        - cfg["design_height_um"] / 2
                        + (j + 0.5) * dx,
                    ),
                    size=mp.Vector3((hi - lo) * dx, dx, mp.inf),
                    material=mp.Medium(epsilon=6),
                )
            )
    counts = int(cfg["time_steps"] * steps_multiplier)
    result = dict(
        meep_version=mp.__version__,
        binary_sha256=protocol["binary_sha256"],
        eps_averaging=averaging,
        material_blocks=len(geometry),
        steps=counts,
        protocol=protocol,
        source_callback_times_tau=source_times,
        source_sample_checks=source_checks,
    )

    def simulate(device):
        sim = mp.Simulation(
            cell_size=mp.Vector3(*protocol["cell_size_um"]),
            resolution=1000 / cfg["resolution_nm"],
            Courant=protocol["courant"],
            boundary_layers=[mp.PML(cfg["pml_um"])],
            geometry=geometry if device else [],
            eps_averaging=averaging,
            sources=[
                mp.Source(
                    mp.CustomSource(
                        waveform,
                        start_time=0,
                        end_time=cfg["source_duration_fs"]
                        * 1e-15
                        / protocol["time_unit_seconds"],
                        is_integrated=False,
                    ),
                    component=mp.Ez,
                    center=mp.Vector3(0, cfg["source_y_um"]),
                    size=mp.Vector3(cfg["source_span_um"], 0),
                )
            ],
        )
        y = protocol["focal_y_um"] if device else protocol["incident_y_um"]
        dft = sim.add_dft_fields(
            [mp.Ez, mp.Hx],
            frequency.tolist(),
            center=mp.Vector3(0, y),
            size=mp.Vector3(cfg["design_width_um"], 0),
            decimation_factor=1,
        )
        reference_flux = (
            None
            if device
            else sim.add_flux(
                frequency.tolist(),
                mp.FluxRegion(
                    center=mp.Vector3(0, y),
                    size=mp.Vector3(cfg["design_width_um"], 0),
                    direction=mp.Y,
                ),
                decimation_factor=1,
            )
        )
        trace = []

        def record(s):
            trace.append(
                float(
                    np.real(
                        s.get_field_point(mp.Ez, mp.Vector3(0, protocol["focal_y_um"]))
                    )
                )
            )

        start = perf_counter()
        sim.run(record, until=lambda s: s.meep_time() >= (counts - 0.25) * dt)
        x, y_meta, z_meta, weights = sim.get_array_metadata(dft_cell=dft)
        x = np.asarray(x)
        ez = np.stack(
            [sim.get_dft_array(dft, mp.Ez, k).squeeze() for k in range(len(frequency))]
        )
        hx = np.stack(
            [sim.get_dft_array(dft, mp.Hx, k).squeeze() for k in range(len(frequency))]
        )
        native = (
            np.array(mp.get_fluxes(reference_flux))
            if reference_flux is not None
            else None
        )
        result["device" if device else "air"] = dict(
            seconds=perf_counter() - start,
            time_tau=float(sim.meep_time()),
            actual_steps=round(sim.meep_time() / dt),
            x_um=x.tolist(),
            normal_coordinates_um=np.asarray(y_meta).tolist(),
            native_incident_flux=None if native is None else native.tolist(),
            point_integral_tau=float(0.5 * np.sum(np.asarray(trace) ** 2) * dt),
        )
        print(
            "DEVICE" if device else "AIR",
            "done",
            result["device" if device else "air"]["seconds"],
            flush=True,
        )

        def interpolate(values):
            return np.array(
                [
                    np.interp(comparison_x, x, a.real)
                    + 1j * np.interp(comparison_x, x, a.imag)
                    for a in values
                ]
            )

        out = interpolate(ez), interpolate(hx), np.asarray(trace)
        sim.reset_meep()
        return out

    incident_e, incident_h, air_trace = simulate(False)
    focal_e, focal_h, device_trace = simulate(True)
    flux = 0.5 * np.real(focal_e * np.conj(focal_h))
    incident = np.sum(0.5 * np.real(incident_e * np.conj(incident_h)), axis=1) * dx
    intensity = abs(focal_e) ** 2
    efficiencies = []
    own = []
    bounds = []
    for k, profile in enumerate(intensity):
        lo, hi = data["beamz_first_minima_um"][k]
        selected = (comparison_x >= lo - 1e-8) & (comparison_x <= hi + 1e-8)
        efficiencies.append(float(np.sum(flux[k, selected]) * dx / incident[k]))
        minima = (
            np.flatnonzero(
                (profile[1:-1] < profile[:-2]) & (profile[1:-1] <= profile[2:])
            )
            + 1
        )
        left = minima[comparison_x[minima] < 0]
        right = minima[comparison_x[minima] > 0]
        if not len(left) or not len(right):
            own.append(None)
            bounds.append(None)
            continue
        lo, hi = int(left[-1]), int(right[0])
        own.append(float(np.sum(flux[k, lo : hi + 1]) * dx / incident[k]))
        bounds.append([float(comparison_x[lo]), float(comparison_x[hi])])
    result.update(
        wavelengths_nm=wavelengths.tolist(),
        x_um=comparison_x.tolist(),
        incident_flux=incident.tolist(),
        focusing_efficiency_common_bounds=efficiencies,
        focusing_efficiency_own_minima=own,
        first_minima_um=bounds,
        focal_intensity=intensity.tolist(),
        all_incident_flux_positive=bool(np.all(incident > 0)),
    )
    assert (
        source_checks["half_step_calls"] > 0
        and source_checks["max_sample_error"] < 1e-8
    )
    name = "meep_crosscheck" if averaging else "meep_crosscheck_no_averaging"
    if steps_multiplier != 1:
        name += f"_duration_{steps_multiplier:g}"
    (directory / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        directory / (name + ".npz"),
        incident_ez=incident_e,
        incident_hx=incident_h,
        focal_ez=focal_e,
        focal_hx=focal_h,
        air_trace=air_trace,
        device_trace=device_trace,
    )
    print(directory / (name + ".json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("examples/paper_nyquist/main_text_results"),
    )
    parser.add_argument("--steps-multiplier", type=float, default=1)
    parser.add_argument("--no-averaging", action="store_true")
    args = parser.parse_args()
    run(
        args.directory,
        steps_multiplier=args.steps_multiplier,
        averaging=not args.no_averaging,
    )
