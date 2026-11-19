# Nyquist-adjoint paper examples

Start with the [visible-band metalens optimization notebook](../notebooks/paper_nyquist_metalens_2d.ipynb).
It runs the main-text geometry through broadband optimization, binary projection,
and spectral/device evaluation. See [the main-text source audit](MAIN_TEXT_PROVENANCE.md)
for the settings actually published and the unavoidable reconstruction choices.

The [S2 notebook](../notebooks/paper_nyquist_metalens_s2.ipynb) is a separate
fixed-design benchmark. It validates gradients and storage using the supplement's
specified Gaussian pulse. It is not a substitute for the optimization example.

| Profile | Material variables | Timestep | Stored-field stride | Purpose |
|---|---|---|---|---|
| Main text | 500 × 20 cell densities, smooth binary projection | 0.02335 fs | 34 | Broadband device optimization and evaluation |
| Supplement S2 | 501 × 15 nodal controls | 0.005 a/c | 24 | Fixed-design gradient/runtime-method benchmark |

The main-device pulse and optimizer details are not published. The main example
uses an explicitly documented windowed-sinc source based on the cited metalens
formulation. The earlier S2-Gaussian optimization control is preserved in
`gaussian_control_results/`; its uneven spectrum is not presented as the main
broadband result.

Run from the repository root with the project-local environment:

```bash
.venv/bin/python -m examples.paper_nyquist.optimize_metalens_2d --seed 0 --layer-center-y-um -1.5
.venv/bin/python -m examples.paper_nyquist.validate_metalens_2d
.venv/bin/python -m examples.paper_nyquist.field_maps_metalens_2d
```

`main_text_results/` contains the executed design, iteration history, final
gradient checks, incident-normalized efficiency spectra, focal profiles, field
maps, source spectrum, and duration checks. Figure display normalization is
kept separate from efficiency measurement. An exact reproduction of the authors' layout is not claimed. The native PyMeep forward comparison is now executed and recorded
in [MEEP_COMPARISON.md](main_text_results/MEEP_COMPARISON.md).

## Reproduce the independent Meep check

Use the project-local uv environment to export and compare. Run Meep itself with
an existing conda PyMeep interpreter; no Meep installation in `.venv` is needed.

```bash
.venv/bin/python -m examples.paper_nyquist.export_meep_metalens
MEEP_PYTHON=/path/to/your/conda/env/bin/python
"$MEEP_PYTHON" examples/paper_nyquist/meep_metalens_crosscheck.py
"$MEEP_PYTHON" examples/paper_nyquist/meep_metalens_crosscheck.py --steps-multiplier 2
.venv/bin/python -m examples.paper_nyquist.compare_meep_metalens
```

The executed version is PyMeep 1.35.1. The geometry is exported as exact binary
cell rectangles, not an interpolated MaterialGrid. Common focal bounds isolate
forward-solver agreement; independently selected minima are also reported to
expose the red-edge metric sensitivity. No author numerical design is inferred
from the cross-solver agreement.
