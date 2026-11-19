# Metalens reference verification

Run from the repository root with `uv run python examples/validation/metalens_convergence.py` and `uv run python examples/validation/metalens_forward_agreement.py`. JSON files contain executed CPU JAX results (JAX 0.10.2, Python 3.11.16).

The 100/50/25 nm mean focal enhancements are 1.392117, 1.420598 and 1.433605. Successive 50-to-25 nm refinement changes the mean by 0.91% and individual wavelengths by at most 0.975%. This is observed mesh sensitivity, not a bound on continuum error. 100 nm remains an exploratory notebook default; 25 nm is the finest verified reference.

Extending duration from 160 to 240 fs changes mean enhancement by 0.0201% at 50 nm and 0.0132% at 25 nm. Halving timestep at 50 nm changes mean enhancement by 0.00842% (worst wavelength 0.1671%). Increasing CPML thickness from 0.6 to 0.8 µm changes mean enhancement by 0.000294%.

All seven directional finite-difference checks have relative errors below 0.060%, with finite gradients and zero sensitivity outside the design region. This verifies differentiation of each discrete model; spatial convergence of the gradient is assessed below and has not reached 1%. Ordinary and differentiable empty-domain intensity arrays agree to relative L2 error 3.50e-7 after identical DFT amplitude normalization. Device forward execution has not been independently compared with another Maxwell solver or an analytic solution. No absolute physical accuracy or focusing efficiency is claimed.

## Gradient mesh sensitivity

Run `uv run python examples/validation/metalens_gradient_convergence.py`. Four compact C2 density bumps at fixed physical locations and amplitudes are tested on 100, 50 and 25 nm grids at 240 fs. The bumps are sampled at cell centers; no pixel-count normalization is applied. Directional finite differences at steps 0.005 and 0.0025 agree with autodiff to within 0.67% over all 12 cases.

| Perturbation | 100 nm | 50 nm | 25 nm | Relative change 50 to 25 nm |
|---|---:|---:|---:|---:|
| Central | -0.198002 | -0.229425 | -0.222906 | 2.92% |
| Upper | 0.111087 | 0.100765 | 0.096347 | 4.59% |
| Lower | 0.038083 | 0.067132 | 0.079846 | 15.92% |
| Broad | -0.289970 | -0.263660 | -0.249357 | 5.74% |

The derivative signs are stable but magnitudes remain mesh dependent. The test does not establish an asymptotic convergence order or continuum gradient accuracy. Further spatial refinement or an area-averaged/smoother seed representation is needed. Changing the seed representation would define a different discretization study and must be applied consistently on every mesh.

## Further gradient refinement

`metalens_gradient_refinement.py` repeats the study at 25, 12.5 and 6.25 nm with checkpointed autodiff at 240 fs. The four 25 nm derivatives agree with the earlier full-history derivatives within relative tolerance 1e-5. Checkpointing recomputes trajectory segments and retains the same discrete gradient.

| Perturbation | 25 nm | 12.5 nm | 6.25 nm | Last relative change |
|---|---:|---:|---:|---:|
| central_patch | -0.222906 | -0.221731 | -0.221064 | 0.30% |
| upper_patch | 0.096347 | 0.092246 | 0.090477 | 1.96% |
| lower_patch | 0.079846 | 0.083987 | 0.086331 | 2.72% |
| broad_patch | -0.249357 | -0.249211 | -0.248795 | 0.17% |

The last refinement changes central and broad sensitivities by less than 1%, while upper/lower sensitivities still change by 1.96% and 2.72%. The latter changes shrink by roughly a factor of two with each refinement, consistent with a leading first-order discretization effect, but this does not prove asymptotic order or an absolute error bound. All refined directional finite-difference checks pass within 0.37%. The 6.25 nm focal score is 1.443005, versus 1.439608 at 12.5 nm (0.235% change). Full gradient convergence to 1% is not established. For comparing adjoint algorithms, hold one mesh fixed and distinguish method error from this spatial discretization error.

## Spectral adjoint integration

Run `uv run python examples/validation/metalens_spectral_adjoint.py`. The same 100 nm reference is extended to 400 fs for all three code paths (low-level full-history autodiff, topology autodiff, spectral adjoint). The 160 fs window does not pass the spectral decay check. All paths use the original nearest-cell material sampler and the same fixed empty-domain normalization.

The low-level score is 1.3928512335; topology autodiff and spectral scores are 1.3928511143. The spectral full-array density gradient differs from topology autodiff by relative L2 error 8.03e-6 (0.000803%). The two directional finite-difference errors are 0.000853% and 0.0369%. The spectral calculation uses three frequency solves and stores 1,353 design DFT values; forward terminal/peak ratio is 8.38e-7 and adjoint ratios are below 1.66e-5. These are same-mesh method checks, not continuum error bounds or performance benchmarks.

A second same-mesh check at 50 nm (`--dx-um 0.05`) gives autodiff score 1.4203121662 and spectral score 1.4203119278. Full-array gradient relative error is 6.77e-6 (0.000677%); the worst directional finite-difference error is 0.0136%. Forward terminal/peak ratio is 3.10e-7, and all adjoint ratios are below 3.04e-5. Results are in `metalens_spectral_adjoint_50nm.json`.

Focused tests: 9 field-intensity/source-validation tests, 7 existing spectral-gradient tests, 5 broadband-grouping tests, 17 modal-objective unit tests and 3 public-export checks passed. Ruff checks and notebook execution passed.

## Full-sampling discrete time adjoint

Run `uv run python examples/validation/metalens_time_adjoint.py`. At the original 100 nm, 160 fs setup, the explicit time adjoint and low-level full-history autodiff both give 1.3921173811. The full density gradient relative L2 difference is 1.29e-6 (0.000129%). Directional finite-difference errors are 0.00327% and 0.0284%. One reverse scan executes all 715 timesteps; the forward pass retains 322,465 FP32 electric increments in the design region (1,289,860 bytes). No adjoint history is stored. No terminal decay approximation or temporal downsampling is used.

The backend uses the same balanced source-free Yee/CPML transition as the spectral adjoint. At reverse step n, it adds the transpose of that step's monitor observation to the incoming dual, accumulates `-lambda_E * (E_new-E_old)/eps` on design Yee supports, then transposes the physics step. The material-map VJP returns cell-density sensitivities. The forward history contains increments at all timesteps, not full-domain states; this is the stride-one baseline for later Nyquist work. It is currently limited to 2D with the existing lossless, source/CPML-free design and full-run rectangular monitor restrictions. The notebook's final comparison also runs this backend at the shared 400 fs window.

For this milestone, 30 focused field-intensity, finite-horizon modal, spectral-regression, broadband-grouping and export checks passed, plus the newly added 3D-rejection check (31 distinct checks total). The two short modal tests were repeated successfully after tightening storage assertions. The notebook executed with a 400 fs manual-time gradient relative error of 1.45e-6 against autodiff, alongside the spectral comparison. Ruff and diff checks passed.

## Sampled-overlap implementation and sweep

Run `uv run python examples/validation/metalens_sampled_adjoint.py`, then `uv run python examples/validation/plot_metalens_sampling.py`. `sampling_stride=k` on the time-adjoint backend keeps fine-step electric increments at indices 0,k,2k,… and weights each overlap by `min(k,T-index)`. Both FDTD sweeps and monitors still execute every fine timestep. No dense history is formed and then sliced; the retained buffer has ceil(T/k) rows. Stride one is the exact reference; larger strides approximate the gradient.

This is a discrete increment-form adaptation of the paper's sampled-overlap strategy. The sampled product's bandwidth and finite-window endpoints matter. The source FFT cutoff at relative amplitude 1e-6 is about 359.83 THz, suggesting a source-only stride of 6 at this timestep. That is descriptive, not a certified bandlimit for the forward/adjoint overlap. This earlier sweep uses explicit strides; automatic calculation from a supplied bound is implemented in the frequency-free extension below. Beyond the valid band, aliasing errors are nonmonotonic, as the stride-16 result demonstrates.

All measured cases use the same 100 nm, 400 fs experiment (1,786 steps), source, density, objective and empty-domain normalization. The score stays 1.39285111. Stride one agrees with low-level autodiff to relative gradient error 1.35e-6.

| Method | Stride | Full gradient error vs stride one | Retained forward-design bytes |
|---|---:|---:|---:|
| Time adjoint, full sampling | 1 | reference | 3,221,944 |
| Sampled time adjoint | 2 | 0.000037% | 1,610,972 |
| Sampled time adjoint | 3 | 0.009703% | 1,075,184 |
| Sampled time adjoint | 4 | 0.035816% | 806,388 |
| Sampled time adjoint | 6 | 0.750495% | 537,592 |
| Sampled time adjoint | 8 | 0.194152% | 404,096 |
| Sampled time adjoint | 10 | 51.840695% | 322,916 |
| Sampled time adjoint | 12 | 138.551961% | 268,796 |
| Sampled time adjoint | 16 | 0.733291% | 202,048 |
| Spectral adjoint (3 frequencies) | — | 0.000834% | 10,824 |

Stride four passes directional finite differences within 0.042% and retains 3.996× less forward design data than stride one. The full gradient error is used alongside directional checks, which can miss errors orthogonal to the chosen direction. These are same-mesh algorithm checks, not continuum accuracy claims.

Warmed CPU gradient calls take roughly 0.12 s for the time methods and 0.60 s for this spectral configuration. Compilation is excluded from these medians of two calls. This small example shows no meaningful temporal-downsampling speedup; spectral storage is much smaller at only three frequencies. Retained storage counts only the forward design buffers (real increments versus complex DFTs), not adjoint workspaces, monitor buffers, autodiff tapes or peak RAM/VRAM. Numerical results, timing samples and diagnostics are saved in `metalens_sampled_adjoint.json`; the plot is `metalens_sampling_tradeoff.png`.

Sampling milestone validation: 58 focused field/intensity, sampled-quadrature, finite-horizon, spectral-gradient, broadband-grouping, modal-objective and public-export tests passed. The notebook executed with no cell errors. Ruff and diff checks passed.

## Frequency-free objective, automatic sampling and field-overlap validation

Run `uv run python examples/validation/metalens_time_integrated.py` and `uv run python examples/validation/plot_metalens_time_integrated.py`. The simulation replaces the frequency monitor with an interval-one focal FieldRecorder. `TimeIntegratedIntensity` integrates weighted E² over time and normalizes by a fixed empty-domain integral. The physical 0.2 µm window is rebuilt on the recorder's 40 cell-center samples, rather than the old DFT monitor's 41 nodes. This is a different score from the earlier three-frequency objective. There are zero DFT frequencies in the forward and reverse programs.

Automatic sampling uses the supplied bound 360 THz and safety multiplier 1.25, resolving to stride 4. It calculates the paper's Nyquist interval with a margin, not a certified gradient-error tolerance. An explicit stride can override it; diagnostics identify excursions beyond the safety-adjusted bound. The integer stride is capped at the finite horizon before reciprocation to handle very small positive frequency bounds without overflow.

Both electric-increment overlap and forward-field/adjacent-dual-difference overlap are implemented. At stride one they are equivalent by discrete summation by parts with E_0=0 and lambda_T=0; the field formula includes the terminal boundary term and does not require pulse decay. After sampling they are different quadratures and are evaluated independently. No reconstruction of a dense forward history is performed.

| Form | Stride | Relative full-gradient error vs autodiff |
|---|---:|---:|
| Increment | 1 | 0.000117% |
| Field | 1 | 0.000119% |
| Increment | auto → 4 | 0.000128% |
| Field | auto → 4 | 0.000222% |
| Increment | 6 | 0.000136% |
| Field | 6 | 0.000240% |
| Increment | 12 | 189.66% |
| Field | 12 | 188.80% |

All tested methods produce the same time-integrated score, 1.41459703. Full and auto-stride checks pass directional finite differences within 0.0063%. The full-sampling forward design history occupies 3,221,944 bytes; automatic sampling retains 806,388 bytes. Both retain an additional 285,760-byte forward monitor trace, and reverse trace cotangents/workspaces are not counted by those forward-storage figures. The 4× history reduction is therefore not a 4× reduction in total or peak memory.

A four-step projected gradient-ascent smoke experiment with backtracking improves the full-sampling score from 1.41459703 to 1.64814782. Automatic field-overlap sampling reaches 1.64814746 with nearly identical score history. This verifies that the sampled gradients can drive this small optimization, not convergence to an optimum, a binary fabrication-ready lens, or reproduction of the paper's device performance. Optimization/checkpoint support is also exercised through the public TopologyProblem.run API.

Tests cover both polarizations, both material samplers and both overlap forms on deliberately non-decayed finite windows; ordinary forward values; mixed time/DFT objectives; automatic stride resolution/overrides; invalid controls; tiny-bandwidth horizon capping; and optimizer/checkpoint use. 3D and large-problem peak-memory/performance validation remain unimplemented for the time backend.

These new objective/overlap comparisons establish same-mesh discrete algorithm accuracy. The earlier spatial-convergence results used the three-frequency objective and do not establish continuum-gradient accuracy for this new time-integrated objective.

Validation summary for this extension: the broad 96-case run passed 95 checks and exposed one stale error-message expectation for the expanded objective API. That expectation was updated, and all 34 time-integrated-objective/topology integration checks passed on rerun, including two newly added checks. The union covers 98 distinct checks. Two additional recorder/result contract checks passed (100 distinct checks total). The notebook executed successfully. Ruff and diff checks passed.
