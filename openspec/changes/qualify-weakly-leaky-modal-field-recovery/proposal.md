# Proposal

## Why

[lamina-mode #68](https://github.com/cgubbin/lamina-mode/issues/68) reproduces five field-recovery failures after scalar roots are accepted in Python 0.3.0. TE boundary defects reach 8e-3, so assuming a tolerance-only problem risks accepting invalid modal fields; independent root, sheet and reconstruction qualification must precede a fix.

## What Changes

- Preserve the six-case public reproduction and released/source revision evidence.
- Independently qualify scalar secular roots, leakage rates, outgoing sheets and interface relations using converged higher-precision research calculations.
- Measure chart-to-physical representability and distinguish root error, characteristic cancellation and reconstruction error for each case.
- Add focused qualification regressions and document the demonstrated support/failure envelope. Preserve the existing 1e-8 field gate and typed failure contract.
- Return a diagnosis review before choosing any production numerical correction. Partial basis results, acceptance-policy changes and production higher-precision dependencies require separate approval; they are not authorised here.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `modal-field-recovery`: explicit precision qualification and independent weakly leaky scalar field validation, separate from numerical root acceptance and modal normalisation.

## Impact

Primary repository: mode Rust/Python tests and evidence. Core scalar Transfer2/Scatter2 and unscaled reconstruction are diagnostic consumers, with no assumed core defect or required refactor. The existing core OpenSpec root coordinates this ecosystem proposal; implementation targeting the sibling mode repository must use an isolated checkout and appropriate filesystem access. Current inspected sources: mode 040df722bf490b5f87356f8d31e16979e6c7517b and core 31d8f0fae5075d2ee08d789f5e93556fc0976e60. No production dependency, convention, root/count contract or public signature change is proposed. This is independent of the walled reduced-reference gate and the exterior development stream.

Priority: P1, independent of P0 reduced-reference work. Estimated human oversight: 4–8 hours across oracle review, diagnosis and regression acceptance; uncertainty is high because the numerical mechanism is unresolved. No prior architectural approval is needed for the bounded diagnostic package. A production correction, altered qualification policy or dependency would return for a separate review decision.

## Authorised correction amendment — 8 December 2026

The initial diagnostic scope above is preserved as history. The maintainer now explicitly authorises implementation, PR integration, merge and an appropriately versioned release without another approval stop. Add an opt-in finite-distance recovery policy, preserving strict defaults and all original diagnostics. Use two-sided reconstruction by reflecting the isotropic stack and reusing core's existing scalar field machinery, rather than implementing a second Maxwell propagator. Preserve the retained accepted point, outgoing-sheet provenance and separate unresolved leakage qualification. Initially support positive-index lossless isotropic open stacks at real frequency, on physically outgoing local sheets away from thresholds; reject unsupported cases explicitly. Expose the option and evidence in Rust and Python modal-basis workflows. Do not claim a precise lifetime from finite-distance field accuracy. New Rust configuration fields and Python record fields require a minor release and documented migration. The implementation requires only an additive public field-container constructor in core; no new numerical core API or precision dependency is required.
