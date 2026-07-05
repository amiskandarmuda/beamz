# DFT Monitor Design

## Goal

Define a BeamZ-native DFT monitor design that is mathematically clear, compatible with the current codebase, and suitable for incremental implementation on top of the existing `Monitor` and `Simulation` APIs.

## Current BeamZ State

BeamZ already has the first pieces of a DFT monitor system:

- `Monitor` supports `dft_enabled`, `dft_frequencies`, `dft_components`, time-window controls, and per-component phasor accumulation.
- `Monitor.get_dft_component()` already exposes the canonical `(nfreq, npoints)` matrix representation.
- compiled monitor execution already carries DFT-related packed metadata
- `Simulation.extract_port_waves_dft()` and `Simulation.get_S_matrix_modal_dft()` already use DFT monitor data for modal extraction

This means BeamZ does not need a greenfield DFT monitor design. It needs a clearer public model and a cleaner progression from low-level phasors to derived observables.

## Recommendation

BeamZ should treat the complex field phasor as the primary DFT monitor output.

That means:

1. One geometric `Monitor` type remains the base monitor object.
2. The low-level DFT output is the complex field data for selected components over a monitor region.
3. Flux, modal coefficients, and broadband S-parameters are derived operations built on those phasors.
4. Public API ergonomics can later grow toward named monitor flavors, but the first implementation branch should not split the runtime into multiple new monitor subclasses.

## Why This Fits BeamZ

This approach is the best fit for BeamZ for three reasons.

### 1. It matches the current codebase

BeamZ already stores monitor geometry and recording behavior in a single `Monitor` class. Adding several new runtime monitor classes now would create an API split before the base DFT pipeline is fully stabilized.

### 2. It matches the existing conceptual note

The note in `beamz/devices/monitors/README.md` already describes monitors as:

- geometry
- observable
- temporal reduction
- spatial reduction

That model is closer to a single configurable monitor primitive than to a rigid class hierarchy.

### 3. It keeps derived quantities consistent

If flux, mode overlap, and S-parameters are all computed from the same aligned phasor data:

- the phase convention stays uniform
- E/H staggering corrections happen once
- validation becomes easier
- future observables such as energy spectra and near-to-far transforms can reuse the same DFT field data

## Reference Mapping

The external references are useful, but each helps with a different layer.

### FDTDx

Most suitable architectural reference for BeamZ.

What to borrow:

- `PhasorDetector` as the conceptual base primitive
- `PoyntingFluxDetector` as a derived observable
- `ModeOverlapDetector` as a projection built on phasor fields

What not to copy directly:

- a full detector class split before BeamZ’s core monitor pipeline is stabilized

### Meep

Most suitable math and validation reference.

What to borrow:

- distinction between `dft_fields` and `dft_flux`
- flux as a derived product of E/H DFT fields
- mode-monitor interpretation on top of DFT surfaces

### Hyperwave Community

Most suitable ergonomics reference.

What to borrow later:

- `MonitorSet`
- automatic port monitor creation
- transmission analysis helpers around recorded field data

### Tidy3D

Most suitable public naming reference.

What to borrow later:

- public names such as `FieldMonitor`, `FluxMonitor`, `ModeMonitor`
- docs language for what each frequency-domain monitor returns

### LuzFDTD

Useful implementation sanity check for explicit rolling DFT accumulation over monitor regions.

### fdtdz

Useful performance caution: running DFT updates increase bandwidth cost and should stay selective in:

- region size
- frequency count
- monitored components

## Proposed BeamZ API Direction

### Keep now

Keep the current base object:

- `Monitor(start=..., end=..., ...)`

Keep DFT configuration fields on the monitor itself:

- `dft_enabled`
- `dft_frequencies`
- `dft_components`
- `dft_t_start`
- `dft_t_end`
- `dft_window`

### Make explicit in docs and tests

Document that a DFT-enabled monitor means:

- BeamZ accumulates complex phasors of selected field components
- the canonical returned shape is `(nfreq, npoints)`
- magnetic components are phase-aligned to electric components before derived use

### Build derived APIs on top

The derived APIs should be organized as:

- field phasor retrieval:
  - `monitor.get_dft_component("Ez")`
- flux spectrum retrieval:
  - helper on `Monitor` or `Simulation` that combines field phasors into power through a surface
- mode overlap retrieval:
  - simulation-level projection helper using solved eigenmodes
- broadband S-matrix:
  - simulation-level orchestration over source and output monitors

## Integration Plan for BeamZ

The clean integration path for the fork is:

### Phase 1: Formalize the foundation

- document the phasor math and conventions
- document that DFT field phasors are the base frequency-domain monitor output
- tighten tests around canonical shape, normalization, and E/H phase alignment

### Phase 2: Make derived observables explicit

- add a first-class helper for frequency-domain flux from monitor phasors
- document the relationship between raw DFT field components and flux
- reduce ambiguity between `frequency_flux_spectrum` and full DFT component maps

### Phase 3: Clarify modal workflows

- formalize port monitor requirements for `extract_port_waves_dft()`
- document mode overlap normalization and reference-monitor semantics
- connect the DFT monitor docs to the S-matrix workflow

### Phase 4: Add ergonomics

- optional `MonitorSet` or port-monitor helper inspired by Hyperwave Community
- optional user-facing wrappers like `FieldMonitor`, `FluxMonitor`, `ModeMonitor` if the public API benefits from them

## Risks

### Risk 1: API duplication

If BeamZ adds separate DFT monitor classes too early, it may duplicate:

- geometry handling
- recording-window logic
- compiled monitor packing
- result serialization

Recommendation:
- keep one runtime monitor object in the first implementation branch

### Risk 2: inconsistent frequency-domain semantics

BeamZ currently has:

- raw field histories
- frequency flux accumulation
- DFT component accumulation
- FFT-based spectrum sampling
- CW demodulation

Without a written model, users will not know which path is authoritative.

Recommendation:
- make “DFT phasor monitor” the canonical in-simulation frequency-domain primitive
- treat FFT and CW helpers as adjacent tools, not replacements

### Risk 3: hidden performance cost

Large monitor regions, many frequencies, and many field components can make DFT monitoring expensive.

Recommendation:
- document cost scaling clearly
- keep DFT selection explicit and opt-in

## Testing Expectations

The DFT monitor foundation should be validated by tests that cover:

- known sinusoid recovery
- canonical output shape `(nfreq, npoints)`
- invalid shape rejection when frequency axis is ambiguous
- compiled and non-compiled parity for DFT accumulation
- chunked-run parity for compiled execution
- consistency of DFT-derived modal extraction on synthetic cases

Most of these already exist in BeamZ and should become the baseline contract.

## Decision

For BeamZ, the most suitable design is:

- structural model from FDTDx
- math validation from Meep
- future ergonomics from Hyperwave Community
- later public naming polish from Tidy3D

The branch should therefore focus first on documenting and stabilizing the phasor-centered DFT monitor foundation, not on introducing a large new monitor class hierarchy.
