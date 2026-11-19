"""Plot frequency-free objective gradient checks and short optimization traces."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
report = json.loads(
    (ROOT / "examples/validation/metalens_time_integrated.json").read_text()
)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for form in ("increment", "field"):
    rows = [r for r in report["rows"] if r["form"] == form]
    axes[0].plot(
        [r["resolved_stride"] for r in rows],
        [100 * r["gradient_relative_error"] for r in rows],
        "o-",
        label=form,
    )
axes[0].axvline(
    4, color="gray", linestyle="--", label="automatic stride (supplied bound + margin)"
)
axes[0].set(
    yscale="log",
    xlabel="Sampling stride",
    ylabel="Full gradient error vs autodiff (%)",
    title="Frequency-free time-integrated objective",
)
axes[0].legend(fontsize=8)
for name, values in report["optimization_trajectories"].items():
    axes[1].plot(
        range(len(values)),
        values,
        "o-" if "auto" not in name else "x--",
        label="full sampling" if "auto" not in name else "automatic sampling",
    )
axes[1].set(
    xlabel="Optimization step",
    ylabel="Normalized time-integrated focal intensity",
    title="Four-step optimization smoke check",
)
axes[1].legend()
fig.savefig(ROOT / "examples/validation/metalens_time_integrated.png", dpi=160)
