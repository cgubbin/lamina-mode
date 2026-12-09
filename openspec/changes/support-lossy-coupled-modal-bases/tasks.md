# Tasks

## 1. Complex coupled discovery

- [x] 1.1 Add the coupled channel to windowed basis discovery using existing coupled problem/domain primitives; verify Rust tests for the supplied lossy 0.3um rotated dielectric fixture and isotropic TE/TM union, explicit support rejections and preserved scalar outputs. Document supported classes, window/sheet assumptions and count scope with this change.
- [x] 1.2 Preserve accepted candidates and separate field/normalisation failures in coupled result records; test unresolved counts, unavailable normalisation, near-degenerate groups and owned source/branch provenance without regressions to scalar serialization.

## 2. Physical field and normalisation qualification

- [x] 2.1 Reuse coupled homogeneous recovery for full-vector profiles; qualify the four supplied lossless rotated dielectric geometry/rotation cases and their small-loss continuations against independently refined boundary matching and interface residuals at the design tolerances. Require resolution of the independently tracked field defect before accepting affected fixtures; publish evidence and exclusions.
- [x] 2.2 Qualify the existing bilinear basis normalisation using independent integrals and gauge covariance; explicitly test that coupled physical pole normalisation remains unavailable. Retain arbitrary-gauge fields and accepted roots on postprocessing failure, and document pairing, units, exterior tails and unsupported operations.

## 3. Python consumer contract

- [x] 3.1 Expose family='all' through the existing modal_basis public wrapper and records; run executable lossy isotropic and rotated dielectric examples with complete errors, complex beta, full-vector fields and normalisation evidence. Test lamina-py scalar compatibility and guide lossy enumeration users to explicit complex windows without implicit fallback.
- [ ] 3.2 Verify clean-wheel Rust/Python agreement, complete relevant regression suites and compiler gates; preserve runtime breakdowns and source-pinned independent numerical evidence in a review checkpoint, with no unmeasured performance claim.

## Workflow follow-up

- Return for scientific/API review before merge or publication.
- Keep core directional-split correction, performance optimisation and Green P05 as separate work packages.

## 4. Additional fixture reconciliation

- [x] 4.1 Reproduce and explain the additional synthetic rotated-tensor count discrepancy against independent Maxwell winding/root references; preserve exact inputs, backend gauges and unresolved cells before proposing a correction.
- [x] 4.2 Correct the demonstrated counting/representation issue without shrinking the original window or relaxing acceptance tolerances; qualify root multiplicities and winding counts, physical fields and negative controls before the single coordinated release.
