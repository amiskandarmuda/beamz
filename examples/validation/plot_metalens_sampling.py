"""Plot measured sampled-overlap accuracy and retained forward-design storage."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
report = json.loads(
    (ROOT / "examples/validation/metalens_sampled_adjoint.json").read_text()
)
rows = report["rows"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for row in rows:
    mb = row["retained_forward_design_bytes"] / 1e6
    color = "tab:orange" if row["backend"] == "frequency" else "tab:blue"
    label = (
        "spectral (3 frequencies)"
        if row["backend"] == "frequency"
        else f"stride {row['stride']}"
    )
    if row["gradient_relative_error"] > 0:
        axes[0].scatter(mb, 100 * row["gradient_relative_error"], color=color)
        axes[0].annotate(
            label,
            (mb, 100 * row["gradient_relative_error"]),
            xytext=({5: (5, -14), 6: (-48, 8)}.get(row["stride"], (4, 4))),
            textcoords="offset points",
            fontsize=8,
        )
    axes[1].scatter(mb, 1000 * row["warmed_seconds"], color=color)
    if row["stride"] in (1, 4, 12) or row["backend"] == "frequency":
        axes[1].annotate(
            label,
            (mb, 1000 * row["warmed_seconds"]),
            xytext=(
                (-42, 8)
                if row["backend"] != "frequency" and row["stride"] == 1
                else (4, -14)
                if row["backend"] == "frequency"
                else (4, 8)
            ),
            textcoords="offset points",
            fontsize=8,
        )
axes[0].axvline(
    rows[0]["retained_forward_design_bytes"] / 1e6,
    color="gray",
    linestyle=":",
    label="stride-one reference storage",
)
axes[0].set(
    xscale="log",
    yscale="log",
    xlabel="Retained forward-design storage (MB)",
    ylabel="Gradient error versus stride one (%)",
    title="Accuracy–storage tradeoff (400 fs, 100 nm)",
)
axes[0].legend(fontsize=8)
axes[1].set(
    xscale="log",
    xlabel="Retained forward-design storage (MB)",
    ylabel="Median warmed gradient call (ms)",
    title="CPU runtime: two timed calls after compilation",
)
fig.savefig(ROOT / "examples/validation/metalens_sampling_tradeoff.png", dpi=160)
