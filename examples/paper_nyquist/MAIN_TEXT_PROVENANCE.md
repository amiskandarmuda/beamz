# Visible-band metalens: main-text optimization example

The primary example is now
[`paper_nyquist_metalens_2d.ipynb`](../notebooks/paper_nyquist_metalens_2d.ipynb).
It performs broadband optimization and spectral evaluation. The separate S2
notebook remains a fixed-design gradient/runtime-method validation; it does not
stand in for the device-design example. The telecom teaching problem remains
separate from both paper profiles.

## Published settings used directly

Sources: [arXiv:2607.08159v3](https://arxiv.org/html/2607.08159v3), Section 2.2,
Section 5.3, Section 5.3.2, Figure 4(a,b,f), and Table 1. The manuscript,
supporting TeX, and original Figure 4 image were inspected from the arXiv archive.

| Setting | Main-text example |
|---|---|
| Polarization / excitation direction | 2D Ez, normal illumination from below |
| Stated domain | 5.2 µm × 4 µm |
| Design rectangle | 5 µm × 0.2 µm |
| Materials | Air and relative permittivity 6 |
| Numerical aperture | 0.6 |
| Spatial grid | 10 nm |
| Independent design cells | 10,000 (500 × 20), rather than S2's 501 × 15 controls |
| Time step | 0.02335 fs (the rounded value reported for CFL 0.99) |
| Forward steps | 6,000 (Table 1 standard metalens case) |
| Relevant minimum wavelength for sampling | 490 nm |
| Nyquist stride | 34, computed automatically from the published cutoff and timestep |
| Sampling safety factor | 1.0; the 490 nm cutoff already lies below the 500 nm target band |
| Material parameterization | Density in [0,1], smooth Heaviside projection, ε = 1 + 5 projected density |
| Evaluation band | 500–700 nm |
| Focal profiles | 500, 550, 600, 650, 700 nm |

The focal distance is derived from the specified aperture and NA:
`f = (5 µm / 2) * sqrt(NA**(-2) - 1) = 3.333333 µm`, measured above the
layer top, consistent with the supplement's rounded 3.33 µm offset.

The optimizer evaluates the broadband objective directly in time, without a
list of target frequencies or DFT accumulation. One forward and one reverse
solve compute the sampled gradient per update. Frequencies are introduced only
for the subsequent efficiency spectrum and focal profiles, not as five separate
optimization objectives.

## Missing author settings: explicit reconstruction choices

The paper does not supply the main-device scalar functional in sufficient detail
to distinguish every possible time-domain focusing functional. We use the
explicitly documented S2 Eq S5 point integral, `0.5 * sum Ez(focus,t)^2 * dt`,
as the reconstruction of that functional. This is an assumption about the main
device, not evidence that the authors optimized a normalized efficiency ratio.
The factor `1/(a/c)` only converts the solver's SI time units.

Likewise, the authors do not publish the optimizer, learning rate, iteration
budget, projection schedule/threshold, initial seed/distribution, exact sheet
source profile, or absolute layer position for the main-device optimization.
The executable example records these choices:

- PCG64 seed 0, uniform initial cell controls, reflected in x.
- Layer center y=-1.5 µm, placing the focal point at y=1.933333 µm.
- Adam, learning rate 0.04, ten updates at each β=1,2,4,8,16,32 (60 updates).
  Projection threshold 0.5; no added fabrication filter. The finite iteration
  budget is a reconstruction choice, **not a published convergence criterion**.
- The main-device pulse is unspecified. We use the bandpass sinc multiplied
  by a Hamming window described in the [cited metalens study's incident-pulse
  construction](https://pmc.ncbi.nlm.nih.gov/articles/PMC12274888/). Its 100 fs
  duration follows that cited construction. We explicitly adapt the excitation
  to 490–710 nm around this paper's 500–700 nm target (490 nm is the published
  sampling cutoff; the 710 nm red guard is a reconstruction choice). The source
  remains at y=-1.85 µm, with 5.2 µm span and unit sheet amplitude. There is no
  imported dynamic pulse modulation or 300-step schedule from the earlier study.
  The exact source choices cannot be certified as the 2026 authors' settings.

A separate executed Gaussian control is retained in `gaussian_control_results/`.
It uses the **S2** pulse, which is specified for the runtime benchmark but not
for the main-device demonstration. That pulse has a strongly peaked spectrum:
using it for device optimization led to a highly uneven efficiency spectrum.
It is therefore not silently reused as the primary broadband device source.
The windowed-sinc source's relative powers at 500, 550, 600, 650 and 700 nm are
approximately 0.927, 1.000, 0.999, 0.998 and 0.634. This is broadband illumination,
not an exactly equal-weight objective across wavelength.

The paper does not provide the authors' optimized numerical layout; matching
their topology or efficiency curve cannot be certified.


## Evaluation and verification

The final density is thresholded into binary material cells and evaluated as
that binary device, not just as an intermediate gray-density design. The
projected and binary objectives are saved separately to expose thresholding loss.

For evaluation we use signed upward Poynting flux within the first intensity
minima on either side of the on-axis focus, divided by the empty-domain incident
power through the 5 µm lens aperture. The first-minimum definition follows the
[cited metalens study's performance metrics](https://pmc.ncbi.nlm.nih.gov/articles/PMC12274888/).
The exact denominator aperture and quadrature convention are explicit here;
they are not supplied as code in the Nyquist paper. Monitor normal orientation
is accounted for before evaluating physical upward incident power. Missing
first minima produce an invalid spectral sample, not a fabricated spot width.

The point-field optimization objective and this efficiency metric are separate
quantities. Normalized focal profiles are for display only. They are not used
to normalize the efficiency calculation.

Validation includes final-design sampled gradients against checkpointed AD and
M=1 time adjoints, a feasible directional finite difference, and a doubled-duration
check for the binary device's objective and five spectral efficiencies. These
validate this discrete reconstruction, not continuum convergence. The independent
forward comparison with native Meep is documented separately below.
The optional S2 PyMeep control remains unexecuted; the main binary device is now
independently checked with actual PyMeep 1.35.1.

## Reproduce

From the repository root:

```bash
uv run python -m examples.paper_nyquist.optimize_metalens_2d \
  --seed 0 --layer-center-y-um -1.5
uv run python -m examples.paper_nyquist.validate_metalens_2d
```

The first command runs 60 full-resolution updates, saves a checkpoint after every
update, verifies final gradients, and evaluates the 41-wavelength binary-device
spectrum. The second evaluates the initial binary layout, checks duration, and
creates the standalone figures. Changing resolution creates a smoke experiment,
not a paper-resolution reproduction.

The main table's reported 208,000 computational cells equal 520 × 400, but it
does not separately resolve the main-device PML extent. This reconstruction
adopts S2's explicitly documented surrounding 0.7 µm PML, giving a 660 × 540
computational mesh around the 520 × 400 stated region. This is a remaining
main-profile reconstruction assumption; it prevents claiming identical total
cell counts, memory, or runtime to the main-text table. CPML, interface sampling,
and FP32 kernels also differ from the authors' solver. Their aggregate forward
effects at 10 nm are quantified by the native-Meep comparison below.

Five field-intensity maps are generated by a separate forward visualization pass.
The FDTD grid remains 10 nm; the maps are sampled on 20 nm spatial supports and
accumulated online at the Nyquist cadence, with no full-domain time history.
Each displayed map is normalized independently; efficiency uses the separate
signed-flux calculation without that display normalization.

Regenerate all artifacts with the project-local environment:

```bash
.venv/bin/python -m examples.paper_nyquist.optimize_metalens_2d --seed 0 --layer-center-y-um -1.5
.venv/bin/python -m examples.paper_nyquist.validate_metalens_2d
.venv/bin/python -m examples.paper_nyquist.field_maps_metalens_2d
```

## Executed independent PyMeep forward check

See [the complete comparison](main_text_results/MEEP_COMPARISON.md) and
[machine-readable checks](main_text_results/meep_comparison.json). Actual PyMeep
1.35.1 ran the same exported 500×20 binary cells, source-current samples,
physical positions, Courant/time step, 6,000-step horizon and empty-domain
incident reference. The binary and source arrays are checked by SHA-256, and
source values are verified at Meep's half-step callback times. No re-optimization
or MaterialGrid resampling is introduced. Native Meep geometric subpixel
averaging and PML remain distinct from BeamZ's cell-to-Yee map and CPML.

Both fields are evaluated on the same physical transverse coordinates. Collected
and incident power use the same `0.5*Re(Ez*conj(Hx))` quadrature within each
solver; raw native Meep flux conventions are not mixed with manual field
integration. Raw DFT scaling cancels in the ratio. The air-only denominator is
independent of the device in both solvers.

Maximum common-bound efficiency disagreement is 0.799 percentage points across
41 wavelengths. Maximum normalized-profile relative L2 error is 2.008%; the
raw time-domain point objective differs by 0.604%. Doubling Meep duration changes
common-bound efficiencies by at most 0.00592 points. These are forward checks;
no independent Meep adjoint gradient was evaluated.

When the first minima are selected independently, the maximum difference grows
to 3.295 points near the red-edge shoulder, where small field-profile changes
can move the selected minimum. Both curves and aperture widths are preserved.
This validates the reconstructed device's forward response, not the unknown
authors' optimized numerical layout or their full optimization protocol.
