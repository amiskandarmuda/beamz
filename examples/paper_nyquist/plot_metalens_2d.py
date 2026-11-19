"""Plot the executed main-text reconstruction without rerunning the optimizer."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .metalens_2d import MetalensConfig


def plot_source_spectrum(directory, configuration):
    cfg = MetalensConfig(**configuration)
    wavelengths = np.linspace(500, 700, 41)
    frequency = 299792458.0 / (wavelengths * 1e-9)
    time = (np.arange(cfg.time_steps) + 0.5) * cfg.dt
    phase = np.exp(-2j * np.pi * frequency[:, None] * time)
    curves = {}
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for profile, label in [
        ("sinc_hamming", "Main example: windowed sinc"),
        ("gaussian", "Supplement S2 Gaussian control"),
    ]:
        source = replace(cfg, source_profile=profile).source_waveform(cfg.time_steps)
        power = abs(phase @ source.astype(np.float64)) ** 2
        power /= power.max()
        curves[profile] = power.tolist()
        ax.plot(wavelengths, power, label=label)
    ax.set(
        xlabel="Wavelength (nm)",
        ylabel="Relative source spectral power",
        title="Broadband source coverage (separate main and S2 profiles)",
        xlim=(500, 700),
        ylim=(0, 1.05),
    )
    ax.legend()
    fig.savefig(directory / "source_spectrum.png", dpi=180)
    plt.close(fig)
    (directory / "source_spectrum.json").write_text(
        json.dumps(
            dict(wavelengths_nm=wavelengths.tolist(), relative_power=curves), indent=2
        )
        + "\n"
    )


def plot_results(directory):
    directory = Path(directory)
    report = json.loads((directory / "optimization.json").read_text())
    spectrum = json.loads((directory / "spectrum.json").read_text())
    cfg = report["configuration"]
    plot_source_spectrum(directory, cfg)
    nx = round(cfg["design_width_um"] / (cfg["resolution_nm"] / 1000))
    ny = round(cfg["design_height_um"] / (cfg["resolution_nm"] / 1000))
    extent = (
        -cfg["design_width_um"] / 2,
        cfg["design_width_um"] / 2,
        cfg["layer_center_y_um"] - cfg["design_height_um"] / 2,
        cfg["layer_center_y_um"] + cfg["design_height_um"] / 2,
    )
    with np.load(directory / "design.npz") as data:
        mask = data["mask"]
        initial = data["initial_density"][mask].reshape(ny, nx)
        binary = data["binary_density"][mask].reshape(ny, nx)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    im = axes[0, 0].imshow(
        1 + 5 * binary,
        origin="lower",
        extent=extent,
        aspect="auto",
        vmin=1,
        vmax=6,
        cmap=ListedColormap(["white", "black"]),
        interpolation="nearest",
    )
    axes[0, 0].set(
        title=f"Optimized binary cell layout ({cfg['resolution_nm']:g} nm)",
        xlabel="x (µm)",
        ylabel="y (µm)",
    )
    fig.colorbar(im, ax=axes[0, 0], label="Relative permittivity", ticks=[1, 6])
    history = report["history"]
    steps = [r["iteration"] for r in history]
    axes[0, 1].plot(steps, [r["value_before_update"] for r in history], color="#346994")
    for i, row in enumerate(history):
        if i == 0 or row["beta"] != history[i - 1]["beta"]:
            axes[0, 1].axvline(row["iteration"], alpha=0.15, color="black")
            axes[0, 1].text(
                row["iteration"],
                0.98,
                f"β={row['beta']:g}",
                transform=axes[0, 1].get_xaxis_transform(),
                va="top",
                fontsize=8,
            )
    axes[0, 1].set(
        title="Broadband time-domain optimization",
        xlabel="Update",
        ylabel="Raw focal integral (a/c time units)",
    )
    wl = np.asarray(spectrum["wavelengths_nm"])
    efficiency = np.asarray(spectrum["focusing_efficiency"], dtype=float)
    axes[1, 0].plot(
        wl, 100 * efficiency, color="#bf6134", label="Optimized binary reconstruction"
    )
    initial_file = directory / "initial_spectrum.json"
    if initial_file.exists():
        reference = json.loads(initial_file.read_text())
        axes[1, 0].plot(
            reference["wavelengths_nm"],
            100 * np.asarray(reference["focusing_efficiency"], dtype=float),
            "--",
            color="gray",
            label="Initial binary layout",
        )
    axes[1, 0].set(
        title="First-minimum focusing efficiency",
        xlabel="Wavelength (nm)",
        ylabel="Incident-normalized power (%)",
        xlim=(500, 700),
    )
    axes[1, 0].legend(fontsize=8)
    profiles = np.asarray(spectrum["focal_intensity"])
    x = np.asarray(spectrum["x_um"])
    for wavelength in (500, 550, 600, 650, 700):
        k = int(np.argmin(abs(wl - wavelength)))
        axes[1, 1].plot(x, profiles[k] / np.max(profiles[k]), label=f"{wl[k]:g} nm")
    axes[1, 1].set(
        title="Focal-plane intensity at five wavelengths",
        xlabel="x (µm)",
        ylabel="Normalized |Ez|²",
        xlim=(-1.5, 1.5),
    )
    axes[1, 1].legend(fontsize=8)
    fig.suptitle(
        "Broadband visible metalens — 10 nm Nyquist-adjoint reconstruction",
        fontsize=11,
    )
    fig.savefig(directory / "results.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 3.5), layout="constrained")
    for ax, array, title in zip(
        axes,
        (initial, binary),
        ("Explicit initial random controls", "Final binary cell design"),
        strict=True,
    ):
        ax.imshow(
            array,
            origin="lower",
            extent=extent,
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap="gray_r",
            interpolation="nearest",
        )
        ax.set(title=title, xlabel="x (µm)", ylabel="y (µm)")
    fig.savefig(directory / "layouts.png", dpi=180)
    plt.close(fig)
    return directory / "results.png"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("examples/paper_nyquist/main_text_results"),
    )
    print(plot_results(parser.parse_args().directory))
