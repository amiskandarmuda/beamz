# Executed visible-band metalens reconstruction

The main-text workflow was run at 10 nm with 10,000 cell controls, a 0.02335 fs
timestep, 6,000 forward/reverse steps, and automatic Nyquist stride 34. Sixty
Adam updates used the explicit reconstruction settings in
[MAIN_TEXT_PROVENANCE.md](../MAIN_TEXT_PROVENANCE.md).

The primary source is the documented windowed-sinc reconstruction. The separate
S2 Gaussian control is not presented as the broadband device result.

- Initial binary point objective: 0.101342380.
- Final projected point objective: 0.793217301.
- Final binary point objective: 0.793172598 (7.827× initial).
- Objective loss upon binary thresholding: 0.00564%.
- Intermediate projected material before thresholding: 0.14% of cells.
- Final binary efficiency over all 41 wavelengths: 55.10–79.15%.

| Wavelength | Binary focusing efficiency |
|---|---:|
| 500 nm | 78.132% |
| 550 nm | 74.205% |
| 600 nm | 66.011% |
| 650 nm | 61.691% |
| 700 nm | 61.229% |

Final-design gradient checks:

- M=34 versus autodiff (M=1): 0.33632% relative L2 error.
- M=34 versus time (M=1): 0.33623% relative L2 error.
- Feasible directional finite difference: 0.12118% relative error.

Doubling the binary-device duration to 12,000 steps changed the point objective
by 0 relative (float32 measurement),
and changed the five checked efficiencies by at most
0.00331 percentage points.
The sampled design-field history uses
7,448,868 bytes; this is not peak process memory.

The 60-update budget is explicit, not a recovered author stopping criterion.
The optimization history approaches a plateau; this does not certify a global
optimum. The results validate this discrete reconstruction, not spatial
convergence or the authors' numerical topology. Independent Meep forward
agreement is now recorded in [MEEP_COMPARISON.md](MEEP_COMPARISON.md). Unpublished
pulse/optimizer/placement settings and PML assumptions remain documented.
