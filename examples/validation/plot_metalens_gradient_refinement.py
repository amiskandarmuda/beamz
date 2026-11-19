import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
a = json.loads(
    (root / "examples/validation/metalens_gradient_convergence.json").read_text()
)
b = json.loads(
    (root / "examples/validation/metalens_gradient_refinement.json").read_text()
)
r = a[:2] + b
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for name in r[0]["perturbations"]:
    x = np.array([v["dx_um"] * 1000 for v in r])
    y = np.array([v["perturbations"][name]["derivative"] for v in r])
    (line,) = axes[0].plot(x, y, "o-", label=name.replace("_", " "))
    axes[1].plot(
        x[1:],
        100 * abs(np.diff(y) / y[1:]),
        "o-",
        color=line.get_color(),
        label=name.replace("_", " "),
    )
axes[0].set(
    xlabel="Grid spacing (nm)",
    ylabel="Directional derivative",
    title="Same physical perturbations on every mesh",
)
axes[0].legend()
axes[1].axhline(1, color="k", linestyle="--", label="1% successive change")
axes[1].set(
    xlabel="Finer grid spacing (nm)",
    ylabel="Change from preceding mesh (%)",
    title="Successive refinement sensitivity",
    yscale="log",
)
axes[1].legend()
fig.savefig(root / "examples/validation/metalens_gradient_refinement.png", dpi=160)
