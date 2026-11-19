# Metalens reconstruction: source audit and scope

This document audits the **fixed-design time-domain benchmark in
Supplementary S2 of arXiv:2607.08159v3**, not the optimized Figure 4 device.
For the main-text device optimization, see [the main-text example audit](MAIN_TEXT_PROVENANCE.md).
The original small telecom metalens notebook is a teaching/reference problem;
it is not a reproduction of the paper's visible-band geometry.

Sources inspected:

- [Main paper and included supporting information, v3](https://arxiv.org/html/2607.08159v3).
- [Supplement S2.2 / Table S1](https://arxiv.org/html/2607.08159#Sx1.SS2.SSS2).
- [Supplement S2.4 / Eqs S5–S6](https://arxiv.org/html/2607.08159#Sx1.SS2.SSS4).
- [Meep 1.30.0 source waveform](https://github.com/NanoComp/meep/blob/v1.30.0/src/sources.cpp),
  [current definition](https://github.com/NanoComp/meep/blob/v1.30.0/src/meep.hpp),
  [source timing](https://github.com/NanoComp/meep/blob/v1.30.0/src/step.cpp), and
  [focal-field decay rule](https://github.com/NanoComp/meep/blob/v1.30.0/python/simulation.py).
- [Cited metalens formulation, Eq 19 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12274888/).
  This earlier study distinguishes the point-field objective from the
  first-intensity-minimum focusing-efficiency metric. Its different pulse and
  optimization schedule are **not** imported into the 2026 benchmark.

The arXiv source archive was inspected: it includes the manuscript, supporting
TeX, figures and bibliography, but no simulation implementation or numerical
optimized design. The earlier cited paper makes its code/data available upon
request. No author communication was sent, and no unpublished code was obtained.

## Objective correction

S2.4 explicitly defines `F_TD = 0.5 * sum_n |Ez(t_n, focal point)|^2 * dt`.
The reconstruction implements that exact scalar functional with **one spatial
point**, no finite focal window, no empty-domain normalization, and the factor
1/2. The field recorder uses its compiled bilinear point interpolation and is
sampled every timestep. `reference_integral=None` requests the raw integral.
The SI result has units field squared seconds. Dividing it and its gradient by
`a/c` reports the same dimensionless time units used by Meep, without changing
spatial weighting or introducing an incident-field normalization.

The main text describes broadband focusing efficiency as the device goal and
reports an efficiency spectrum. That does not make the runtime-benchmark
objective an efficiency ratio. A point intensity integral and energy collected
inside the first focal minimum are different quantities. No focusing-efficiency
spectrum is claimed for our unoptimized random reconstruction.

## Published S2 parameters reproduced

| Item | S2 setting | Implementation |
|---|---|---|
| Units | `a = 1 um`, time in `a/c` | SI solver, explicit conversion in results |
| Polarization | 2D Ez | TM xy |
| Physical region | 5.2a by 4a, surrounded by PML | 6.6a by 5.4a computational grid |
| PML thickness | 0.7a | 0.7 um CPML; formulation differs from Meep |
| Design rectangle | 5a by 0.2a | Same physical dimensions |
| Relative epsilon | 1 to 6 | `1 + 5*rho` |
| Material controls | 501 by 15 | 501 x controls, 15 y controls; retained independently of FDTD grid |
| Control interpolation | MaterialGrid | Nodal bilinear map on actual TM Ez supports |
| Symmetry | Random initial design, fixed seed, mirror symmetry | Explicit PCG64 seed and x reflection |
| Line source | y = -1.85a | Same physical location, uniform electric sheet current |
| Gaussian | fc = 1.714286 c/a, fwidth = 0.571429 c/a, cutoff 5 | Meep-1.30 dipole-derived real current, not a Gaussian cosine substitute |
| Source support | approximately 17.5 a/c | `sigma=1/fwidth`, peak=cutoff*sigma, derivative of truncated dipole |
| Focal point | 3.33a above design top | Exact offset from configured layer center |
| Resolution | 100 pixels/a | **10 nm** in the executed paper-resolution run |
| Courant | 0.5 | `dt = 0.005 a/c`, not the main-text CFL/time step |
| Stop condition | Focal Ez squared decay, 10a/c window, 1e-4 | Window peak/global peak rule, checked strictly after the window |
| Time floor/cap | 67.5 / 2000 a/c | Same floor/cap; stop time frozen for gradient comparisons |
| Forward storage | M=1 or M=24 | Both evaluated at full paper resolution |
| Adjoint duration | Same as selected forward duration | Exactly the same number of reverse steps |

The native control adapter avoids first resampling 501x15 parameters to 500x20
cell variables and then averaging them a second time onto the Yee lattice.
That would be an additional material-smoothing change. At 10 nm, the design
has 501x21 affected electric nodes but still only 501x15 independent controls.
The exact transpose of the nodal interpolation returns gradients to those
controls. The adapter is private to this fixed-design benchmark and does not
pretend to support the cell-grid optimizer/export interfaces.

## Explicit reconstruction choices, not published facts

The CLI requires both a seed and an absolute layer position so these choices
cannot be mistaken for published values. The executed reconstruction uses:

- **Seed 0**, NumPy PCG64 uniform [0,1] values on the left half, reflected in x.
  The paper does not specify its seed or random distribution.
- **Layer center y=-1.5a**, giving a top at -1.4a and focus at y=1.93a.
  The paper specifies the source position and focal offset, not the absolute
  layer center. This choice fits the documented physical region.
- **Source span 5.2a**, the physical aperture, and default unit sheet-current
  amplitude. The source span and amplitude are not explicitly supplied.

These are exposed inputs, not inferred author settings. Changing them creates
a different reconstruction and is recorded in the JSON configuration/digest.
The 0.7a PML is treated as surrounding the stated physical region, following
S2.2's wording; this also keeps the y=-1.85a source outside PML.

## Keep the main and supplementary profiles separate

Figure 4/Table 1's device demonstration uses the 10 nm grid, epsilon 6,
5 by 0.2 um design, NA 0.6 and 500–700 nm visible band. Its main-text timestep
is 0.02335 fs with CFL 0.99 and its metalens sampling factor is 34, based on
lambda_min=490 nm. Those are **not** S2's `dt=0.005a/c` and `M=24`.
The main-text optimized numerical layout, initialization and complete
optimization settings were not found. We do not substitute our random design
or four-step teaching optimization for the paper's optimized device, nor
claim its 55–60% focusing efficiency or plotted memory/runtime values.

## Solver differences and unreplicated measurements

- BeamZ uses its own CPML and FP32 Yee kernels; the original benchmark used
  Meep's PML and published Meep/PyMeep builds. Subpixel/interface conventions
  have not been independently cross-validated between the solvers.
- The optional `meep_forward_reference.py` uses actual PyMeep, its native
  MaterialGrid and Gaussian source. It is **provided but not executed** because
  PyMeep is not installed in the local uv environment. It imports only NumPy
  and the parameter module, not BeamZ. Do not install the unrelated PyPI
  package named `meep` as a substitute.
- S2's filtered-source FD benchmark, automatic DFT decimation, five randomized
  repetitions and CPU pinning on a Ryzen 9950X are not reproduced by timing the
  BeamZ per-frequency spectral backend on this machine.
- Reported first-call times include compilation and orchestration. They are
  **not** the paper's solve-only wall times. Retained array bytes are not peak
  RAM/VRAM or the paper's whole-process memory figures.
- The baseline stopping horizon is selected once and fixed for AD, explicit
  adjoints and finite differences. We do not differentiate a discrete stopping
  time that changes under perturbation.

## Execute

From the repository root, using the existing uv environment:

```bash
uv run python examples/paper_nyquist/run_metalens_s2.py \
  --seed 0 --layer-center-y-um -1.5
```

This runs the documented 10 nm case, selects the horizon from focal decay,
compares checkpointed AD with M=1 and M=24 adjoints, and checks two finite
Differences. For a quick **non-paper-resolution smoke check** only:

```bash
uv run python examples/paper_nyquist/run_metalens_s2.py \
  --seed 0 --layer-center-y-um -1.5 --resolution-nm 50
```

The smoke version changes spatial and temporal resolution and scales the
storage cadence toward finer sampling; its results must not be labeled the
published numerical setup. `--fixed-horizon` likewise marks a protocol override.
