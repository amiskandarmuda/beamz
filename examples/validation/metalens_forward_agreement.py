import json
from pathlib import Path

import nbformat
import numpy as np

n = nbformat.read("examples/notebooks/topology_metalens_2d.ipynb", 4)
ns = {}
exec(n.cells[1].source, ns)
r = ns["sim"].updated_copy(normalize_source=None).run(backend="jax")
a = np.abs(r["focus"].get_dft_component("Ez").reshape(ns["empty"].shape)) ** 2
err = float(np.linalg.norm(a - ns["empty"]) / np.linalg.norm(ns["empty"]))
print("Ordinary versus differentiable empty-domain intensity relative error:", err)
assert err < 1e-5
Path("examples/validation/metalens_forward_agreement.json").write_text(
    json.dumps(dict(empty_intensity_relative_error=err), indent=2) + "\n"
)
