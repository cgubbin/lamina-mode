# Complex coupled modal basis

## Purpose

Provide continuous complex-beta modal bases for supported lossy anisotropic multilayers, preserving explicit spectral domains, physical field conventions and numerical evidence.

## ADDED Requirements

### Requirement: Explicit complex coupled search
The windowed modal-basis API SHALL accept the coupled family for supported finite full-tensor layers with isotropic exteriors at a positive real vacuum wavelength. It SHALL require an explicit complex search window and retain its analytic assumptions and exterior-sheet selection.

#### Scenario: Lossy rotated dielectric film
- **WHEN** a supported rotated diagonal dielectric tensor with added isotropic loss is requested on a valid proper-sheet window
- **THEN** Rust and Python return complex coupled candidates or diagnostic unresolved coverage without the separable-family constitutive rejection

### Requirement: Window scoped discovery evidence
The result SHALL retain expected counts, accepted roots, unresolved regions and numerical failures. Complete status SHALL require count reconciliation within the supported window and SHALL NOT imply physical spectral or field-space completeness.

#### Scenario: Budget exhaustion
- **WHEN** the declared complex search cannot reconcile its count within the numerical budget
- **THEN** the result preserves partial discoveries and unresolved regions without returning a complete empty basis

### Requirement: Independently fallible physical operations
Accepted points SHALL retain physical coordinates, source stack and ordered exterior branches. Field recovery and propagation-pole normalisation SHALL be separately fallible and SHALL NOT impose Hermitian unit-power assumptions on lossy modes or discard a root solely because normalisation fails.

#### Scenario: Unavailable normalisation
- **WHEN** an accepted simple candidate has usable homogeneous fields but an unresolved normalisation
- **THEN** the candidate and arbitrary-gauge fields remain available with an explicit normalisation failure

### Requirement: Degeneracy and support diagnostics
Unsupported material classes, interface or branch singularities, ill-conditioned reconstruction and unresolved pole multiplicity SHALL produce explicit diagnostics. Near-degenerate roots SHALL retain grouping evidence without fabricated individual normalisations.

#### Scenario: Unresolved pair
- **WHEN** a coupled pair cannot be isolated reliably
- **THEN** the result reports the unresolved pair or group rather than assigning arbitrary simple-mode scales

### Requirement: Existing API compatibility
The change SHALL preserve lossless guided enumeration and existing scalar complex modal-basis semantics. Coupled requests SHALL use the coupled family without claiming exact TE/TM separation. Documentation SHALL explain the distinct lossless real-guided and complex-window contracts.

#### Scenario: Lossy scalar request through guided enumeration
- **WHEN** a lossy scalar film is passed to the existing lossless enumerator
- **THEN** it retains its explicit eligibility refusal and directs the user to the supported windowed complex API

### Requirement: Independent scientific qualification
Qualification SHALL include scalar TE/TM reduction, small-loss continuation, rotated anisotropic films, full-vector interface conditions and gauge-invariant physical normalisation checks. Agreement between two paths sharing the same characteristic SHALL NOT be the sole reference.

#### Scenario: Vanishing material loss
- **WHEN** isotropic added loss decreases to zero in an isolated rotated-film mode
- **THEN** its propagation constant and gauge-aligned fields converge to independently qualified lossless values with recorded tolerances and conditioning
