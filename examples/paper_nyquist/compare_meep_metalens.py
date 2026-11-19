"""Compare measured PyMeep and BeamZ outputs; no Meep dependency here."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def compare(directory=Path("examples/paper_nyquist/main_text_results")):
    beamz = json.loads((directory / "spectrum.json").read_text())
    meep = json.loads((directory / "meep_crosscheck.json").read_text())
    extended = json.loads((directory / "meep_crosscheck_duration_2.json").read_text())
    optimization = json.loads((directory / "optimization.json").read_text())
    with np.load(directory / "design.npz") as saved:
        bitmap = (
            saved["binary_density"][saved["mask"]].reshape(20, 500).astype(np.uint8)
        )
    assert hashlib.sha256(bitmap.tobytes()).hexdigest() == meep["binary_sha256"]
    assert optimization["configuration"] == meep["protocol"]["configuration"]
    assert (
        meep["protocol"]["source_current_sha256"]
        == extended["protocol"]["source_current_sha256"]
    )
    for run in (meep, extended):
        assert run["source_sample_checks"]["half_step_calls"] > 0
        assert run["source_sample_checks"]["max_sample_error"] < 1e-8
    wl = np.asarray(beamz["wavelengths_nm"])
    np.testing.assert_array_equal(wl, meep["wavelengths_nm"])
    assert meep["binary_sha256"] == extended["binary_sha256"]
    assert (
        meep["device"]["actual_steps"] == 6000
        and extended["device"]["actual_steps"] == 12000
    )
    assert meep["all_incident_flux_positive"] and extended["all_incident_flux_positive"]
    b = np.asarray(beamz["focusing_efficiency"])
    m = np.asarray(meep["focusing_efficiency_common_bounds"])
    own = np.asarray(meep["focusing_efficiency_own_minima"], dtype=float)
    long = np.asarray(extended["focusing_efficiency_common_bounds"])
    delta = m - b
    bp = np.asarray(beamz["focal_intensity"])
    mp = np.asarray(meep["focal_intensity"])
    bp = bp / bp.max(axis=1, keepdims=True)
    mp = mp / mp.max(axis=1, keepdims=True)
    shape_error = np.linalg.norm(mp - bp, axis=1) / np.linalg.norm(bp, axis=1)
    summary = dict(
        meep_version=meep["meep_version"],
        binary_sha256=meep["binary_sha256"],
        wavelengths_nm=wl.tolist(),
        beamz_efficiency=b.tolist(),
        meep_efficiency_common_bounds=m.tolist(),
        meep_efficiency_own_minima=own.tolist(),
        efficiency_difference_pp=(100 * delta).tolist(),
        max_efficiency_difference_pp=float(100 * np.max(abs(delta))),
        rms_efficiency_difference_pp=float(100 * np.sqrt(np.mean(delta**2))),
        max_efficiency_difference_own_minima_pp=float(100 * np.nanmax(abs(own - b))),
        normalized_profile_relative_l2=shape_error.tolist(),
        max_normalized_profile_relative_l2=float(shape_error.max()),
        meep_duration_max_efficiency_change_pp=float(100 * np.max(abs(long - m))),
        meep_point_integral_tau=meep["device"]["point_integral_tau"],
        beamz_point_integral_tau=optimization["binary_objective"],
        point_integral_relative_error=abs(
            meep["device"]["point_integral_tau"] - optimization["binary_objective"]
        )
        / optimization["binary_objective"],
        same_geometry_verified=True,
        same_source_samples_verified=True,
        comparison="Native Meep geometry/subpixel averaging versus BeamZ cell-to-Yee averaging; identical exported binary cells and source samples, common physical x grid and focal bounds",
        criteria=dict(
            common_efficiency_max_difference_pp=1.0,
            normalized_profile_max_relative_l2=0.03,
            duration_max_change_pp=0.05,
        ),
    )
    summary["checks_passed"] = bool(
        summary["max_efficiency_difference_pp"] < 1
        and shape_error.max() < 0.03
        and summary["meep_duration_max_efficiency_change_pp"] < 0.05
    )
    (directory / "meep_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    axes[0, 0].plot(wl, 100 * b, label="BeamZ")
    axes[0, 0].plot(wl, 100 * m, "--", label="Meep: identical focal bounds")
    axes[0, 0].plot(
        wl, 100 * own, ":", alpha=0.7, label="Meep: independently selected minima"
    )
    axes[0, 0].set(
        title="Binary-device focusing efficiency",
        xlabel="Wavelength (nm)",
        ylabel="Efficiency (%)",
    )
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(wl, 100 * delta, color="tab:purple")
    axes[0, 1].axhline(0, color="gray", lw=0.7)
    axes[0, 1].set(
        title="Meep − BeamZ, identical focal bounds",
        xlabel="Wavelength (nm)",
        ylabel="Difference (percentage points)",
    )
    x = np.asarray(beamz["x_um"])
    for target, color in [(500, "tab:blue"), (600, "tab:green"), (700, "tab:red")]:
        k = int(np.argmin(abs(wl - target)))
        axes[1, 0].plot(x, bp[k], color=color, label=f"{target} nm BeamZ")
        axes[1, 0].plot(x, mp[k], "--", color=color, label=f"{target} nm Meep")
    axes[1, 0].set(
        title="Normalized focal profiles",
        xlabel="x (µm)",
        ylabel="Normalized |Ez|²",
        xlim=(-1.5, 1.5),
    )
    axes[1, 0].legend(fontsize=7, loc="upper right")
    bounds_b = np.asarray(beamz["first_minimum_bounds_um"])
    bounds_m = np.asarray(meep["first_minima_um"], dtype=float)
    axes[1, 1].plot(wl, bounds_b[:, 1] - bounds_b[:, 0], label="BeamZ")
    axes[1, 1].plot(wl, bounds_m[:, 1] - bounds_m[:, 0], "--", label="Meep")
    axes[1, 1].set(
        title="Independent first-minimum aperture widths",
        xlabel="Wavelength (nm)",
        ylabel="Width (µm)",
    )
    axes[1, 1].legend(fontsize=8)
    fig.suptitle(
        f"Cross-solver validation: identical binary lens · PyMeep {meep['meep_version']}"
    )
    fig.savefig(directory / "meep_comparison.png", dpi=180)
    plt.close(fig)
    text = "# Meep cross-solver verification\n\n"
    text += f"Actual PyMeep {meep['meep_version']} was run with the exported binary cell geometry, source samples, 10 nm resolution, matched timestep, 0.7 µm surrounding PML, and the same air-only incident reference. No density re-optimization or MaterialGrid resampling was used.\n\n"
    text += "| Wavelength | BeamZ | Meep, common bounds | Meep, own minima |\n|---|---:|---:|---:|\n"
    for target in [500, 550, 600, 650, 700]:
        k = int(np.argmin(abs(wl - target)))
        text += f"| {target} nm | {100 * b[k]:.3f}% | {100 * m[k]:.3f}% | {100 * own[k]:.3f}% |\n"
    text += f"\nAcross all 41 wavelengths, maximum difference with identical integration bounds is **{summary['max_efficiency_difference_pp']:.3f} percentage points**; RMS difference is {summary['rms_efficiency_difference_pp']:.3f} points. Maximum normalized-profile relative L2 error is {100 * summary['max_normalized_profile_relative_l2']:.3f}%. The raw point-integral relative difference is {100 * summary['point_integral_relative_error']:.3f}%.\n"
    text += f"\nDoubling Meep duration to 12,000 steps changes efficiencies with the same integration bounds by at most {summary['meep_duration_max_efficiency_change_pp']:.5f} percentage points. The stated acceptance checks (1 point in common-bound efficiency, 3% profile error, 0.05 point duration change) passed: {summary['checks_passed']}.\n"
    text += f"\n**Metric sensitivity:** independent first-minimum selection differs by up to {summary['max_efficiency_difference_own_minima_pp']:.3f} points, especially near the red-edge shoulder. Common-bound agreement does not erase this sensitivity: both curves and aperture widths are reported. Meep uses its native PML and geometric subpixel averaging; BeamZ uses CPML and cell-to-Yee averaging. These are forward-solver checks, not an independent Meep gradient check or reproduction of the authors' unpublished numerical design.\n"
    (directory / "MEEP_COMPARISON.md").write_text(text)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if not isinstance(v, list)}, indent=2
        )
    )
    if not summary["checks_passed"]:
        raise RuntimeError("Cross-solver comparison failed the stated checks.")
    return summary


if __name__ == "__main__":
    compare()
