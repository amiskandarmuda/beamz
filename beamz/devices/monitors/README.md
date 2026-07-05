# Monitors

BeamZ currently uses a single geometric `Monitor` type with optional recording and accumulation behavior.

The intended conceptual model is:

\[
M : (E, H, t) \rightarrow \text{observable}
\]

with three independent choices:

- region: where the fields are sampled
- temporal reduction: how data is accumulated in time
- spatial reduction: whether raw field maps or integrated quantities are returned

For the DFT workflow, BeamZ should treat the complex field phasor as the primary frequency-domain monitor output.

That means:

- a DFT monitor samples selected components over a region
- the solver accumulates complex phasors at chosen frequencies
- flux, mode overlap, and S-parameters are derived from those phasors
- scheduling stays on the same `Monitor` object via `record_*`, `freq_*`, and `dft_*` fields
- BeamZ does not split this into a `DFTMonitor` or other subclass hierarchy

See:

- [`docs/dft-monitor-math.md`](../../../docs/dft-monitor-math.md) for the mathematical model
- [`docs/superpowers/specs/2026-04-01-dft-monitor-design.md`](../../../docs/superpowers/specs/2026-04-01-dft-monitor-design.md) for the BeamZ-specific design direction
