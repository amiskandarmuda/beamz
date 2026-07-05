# DFT Monitor Mathematics

This note defines the mathematical model for BeamZ frequency-domain monitors.

The goal is to make one primitive precise:

- a monitor samples selected field components on a geometric region during time stepping
- the solver accumulates complex phasors at one or more target frequencies
- derived quantities such as flux, modal amplitudes, and S-parameters are computed from those phasors

This matches the current BeamZ direction and is consistent with common patterns in Meep, FDTDx, Tidy3D, LuzFDTD, and Hyperwave Community.

## 1. Time-Harmonic Convention

We use the engineering time convention

\[
f(t) = \Re\{\tilde{f}(\omega)e^{+i\omega t}\}
\]

where:

- \(f(t)\) is the real-valued time-domain signal
- \(\tilde{f}(\omega)\) is the complex phasor
- \(\omega = 2\pi \nu\) is the angular frequency
- \(\nu\) is the frequency in Hz

With this convention, an in-place discrete accumulation uses the kernel

\[
e^{-i\omega t_n}
\]

so that a pure sinusoid

\[
f(t) = A\cos(\omega t + \phi)
\]

maps to a phasor

\[
\tilde{f}(\omega) = A e^{i\phi}
\]

after the standard factor-of-two normalization used for real signals.

## 2. Monitor Region and Samples

Let a monitor region contain \(N_p\) spatial sample points \(\mathbf{r}_m\), with \(m = 1, \dots, N_p\).

For a chosen field component \(c \in \{E_x, E_y, E_z, H_x, H_y, H_z\}\), the monitor records

\[
u_c(\mathbf{r}_m, t_n)
\]

at discrete times \(t_n\), \(n = 0, \dots, N_t - 1\).

BeamZ stores the frequency-domain monitor data in canonical matrix form

\[
\tilde{U}_c \in \mathbb{C}^{N_f \times N_p}
\]

where:

- axis 0 is frequency
- axis 1 is the flattened monitor sample index

This is already the shape returned by `Monitor.get_dft_component()`.

## 3. In-Place DFT Accumulation

For target frequencies \(\nu_k\), \(k = 1, \dots, N_f\), the unnormalized monitor accumulation is

\[
A_{c,k,m} = \sum_{n \in \mathcal{T}} w_n \, u_c(\mathbf{r}_m, t_n)\, e^{-i2\pi \nu_k t_n}
\]

where:

- \(w_n\) is an optional temporal window
- \(\mathcal{T}\) is the set of time steps inside the monitor recording window

In BeamZ today, the supported windows are:

- rectangular: \(w_n = 1\)
- Hann:

\[
w_n = \frac{1}{2}\left(1 - \cos\left(2\pi \tau_n\right)\right),
\quad
\tau_n = \frac{t_n - t_{\mathrm{start}}}{t_{\mathrm{end}} - t_{\mathrm{start}}}
\]

for \(t_n \in [t_{\mathrm{start}}, t_{\mathrm{end}}]\).

The normalized phasor estimate is

\[
\tilde{U}_{c,k,m} = \frac{2}{\sum_{n \in \mathcal{T}} w_n}\, A_{c,k,m}
\]

The factor of 2 is the standard one-sided normalization for real-valued time signals.

## 4. Yee Grid Time Staggering

Electric and magnetic fields are staggered in time on the Yee scheme.

If electric fields are interpreted at time \(t_n\), then magnetic fields are effectively centered near

\[
t_n - \frac{\Delta t}{2}
\quad \text{or} \quad
t_n + \frac{\Delta t}{2}
\]

depending on the exact update ordering used by the solver.

To compare electric and magnetic phasors at a common phase origin, a half-step phase correction is applied to magnetic components:

\[
\tilde{H}_{\mathrm{aligned}}(\nu)
=
\tilde{H}_{\mathrm{raw}}(\nu)\, e^{+i2\pi \nu \Delta t / 2}
\]

BeamZ already applies this correction in its spectral sampling helpers. This keeps E/H products physically consistent for flux and modal projection.

## 5. Frequency-Domain Poynting Flux

For time-harmonic fields, the time-averaged Poynting vector is

\[
\langle \mathbf{S} \rangle
=
\frac{1}{2}\Re\left\{
\tilde{\mathbf{E}} \times \tilde{\mathbf{H}}^*
\right\}
\]

For a monitor plane with unit normal \(\hat{\mathbf{n}}\), the signed power through the plane is

\[
P(\nu)
=
\int_A
\frac{1}{2}
\Re\left\{
\left(\tilde{\mathbf{E}} \times \tilde{\mathbf{H}}^*\right)\cdot \hat{\mathbf{n}}
\right\}
\, dA
\]

On the discrete grid, BeamZ approximates this as

\[
P(\nu_k)
\approx
\sum_{m=1}^{N_p}
\frac{1}{2}
\Re\left\{
\left(\tilde{\mathbf{E}}_{k,m} \times \tilde{\mathbf{H}}_{k,m}^*\right)\cdot \hat{\mathbf{n}}
\right\}
\Delta A_m
\]

This is the correct derived quantity for a frequency-domain flux monitor. It should be computed from DFT phasors, not accumulated as a separate independent signal definition.

## 6. Modal Projection

Let \((\tilde{\mathbf{E}}^\mathrm{mode}, \tilde{\mathbf{H}}^\mathrm{mode})\) denote a normalized waveguide eigenmode on a monitor plane. The overlap-based modal amplitude is computed from surface integrals of the simulation fields against the mode fields.

One common form for the forward coefficient is

\[
a \propto
\int_A
\left[
\tilde{\mathbf{E}}^\mathrm{sim} \times \left(\tilde{\mathbf{H}}^\mathrm{mode}\right)^*
+
\left(\tilde{\mathbf{E}}^\mathrm{mode}\right)^* \times \tilde{\mathbf{H}}^\mathrm{sim}
\right]
\cdot \hat{\mathbf{n}}
\; dA
\]

and the backward coefficient uses the complementary sign combination.

The exact normalization depends on the chosen mode basis and power normalization convention, but the key point for BeamZ is architectural:

- the mode monitor should consume DFT phasors
- the eigenmode solver should provide the mode fields on the same cross-section
- the projection result should be a derived observable, not a separate low-level recorder

This is already the direction of `Simulation.extract_port_waves_dft()` and `Simulation.get_S_matrix_modal_dft()`.

## 7. Broadband S-Parameters

For a source port \(p\) and output port \(q\), define:

- \(a_p(\nu)\): incident modal amplitude at the source/reference monitor
- \(b_q(\nu)\): outgoing modal amplitude at output monitor \(q\)

Then the frequency-domain scattering coefficient is

\[
S_{qp}(\nu) = \frac{b_q(\nu)}{a_p(\nu)}
\]

In practice, BeamZ should mask or zero the ratio where the incident amplitude is too small:

\[
|a_p(\nu)| < \epsilon_{\mathrm{incident}}
\]

to avoid unstable ratios outside the excited spectral support.

## 8. Recommended BeamZ Primitive

The core DFT monitor primitive for BeamZ should therefore be:

\[
\text{Monitor region}
+ \text{selected components}
+ \text{target frequencies}
\longrightarrow
\tilde{U}_c(\nu_k, \mathbf{r}_m)
\]

Everything else is derived:

- field map monitor: return \(\tilde{U}_c\) directly
- flux monitor: compute \(\frac{1}{2}\Re(\tilde{\mathbf{E}}\times\tilde{\mathbf{H}}^*)\)
- mode monitor: compute overlap against eigenmodes
- S-parameter monitor: normalize modal amplitudes by the source incident amplitude

This is the clearest mathematical model for BeamZ because it:

- matches the current implementation direction
- avoids duplicate accumulation paths
- keeps flux and mode extraction consistent with the same phasor data

## 9. Scheduling Semantics

BeamZ now uses explicit detector scheduling fields on the single `Monitor` object:

- power/history recording: `record_interval`, `record_t_start`, `record_t_end`
- frequency-flux accumulation: `frequency_record_interval`, `freq_t_start`, `freq_t_end`
- DFT accumulation: `dft_record_interval`, `dft_t_start`, `dft_t_end`

For a detector family with interval \(M\), the active sample set is

\[
\mathcal{T}_M =
\left\{
n \;\middle|\;
n \bmod M = 0,\;
t_n \in [t_{\mathrm{start}}, t_{\mathrm{end}}]
\right\}
\]

The legacy `dft_record_every_step` flag is treated as a compatibility alias for
`dft_record_interval = 1`.

## 10. Recursive Oscillator Update

BeamZ keeps DFT accumulation inside the compiled stepping loop and advances the phase kernel
with a recursive oscillator rather than recomputing \(e^{-i\omega t_n}\) at every sampled step.

For each target frequency \(\nu_k\), define

\[
z_{k,n} = e^{-i 2\pi \nu_k t_n}
\]

and a stride rotor for sampling interval \(M\):

\[
r_k = e^{-i 2\pi \nu_k M \Delta t}
\]

Then after the first exact initialization at the first scheduled sample time,

\[
z_{k,n+1} = z_{k,n} \, r_k
\]

This preserves the same mathematical DFT while avoiding repeated transcendental evaluation
inside the hot loop.

## 11. Precision and Cached Modal Analysis

BeamZ stores DFT accumulators as `complex64` by default. This reduces memory traffic and keeps
the compiled monitor state compact while preserving the same normalized output interface.

Modal extraction is also now treated as a per-run derived analysis layer:

- DFT component samples are cached per monitor/component/frequency request
- modal projections are cached per monitor/port/frequency set
- repeated `extract_port_waves_dft()` and `get_S_matrix_modal_dft()` calls reuse the same
  per-run cache
- the cache is invalidated on the next simulation run

## 12. Runtime Modes

BeamZ keeps the public `Simulation.run()` API kwargs-driven, but internally distinguishes:

- `perf` mode: compiled execution with no live animation or extra debug rendering
- `debug` mode: visualization/debug kwargs route through the visual runner

This keeps the fast path lean without introducing a second public run API.

## 13. Reference Notes

These references informed the model above:

- Meep: low-level `dft_fields`, `dft_flux`, and mode-monitor math
- FDTDx: phasor detector, Poynting detector, and mode-overlap detector split
- Tidy3D: clean monitor taxonomy and frequency-domain monitor naming
- LuzFDTD: straightforward explicit rolling DFT accumulation over monitor regions
- Hyperwave Community: practical monitor grouping and transmission post-processing
- fdtdz: useful caution that running DFT accumulation has real bandwidth cost
