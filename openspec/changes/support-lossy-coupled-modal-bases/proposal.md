# Proposal

## Why

Lossy coupled anisotropic stacks are accepted by the underlying Maxwell formulation but cannot be represented by the public complex modal-basis workflow. The real guided enumeration API correctly refuses these materials; users need an explicit supported complex-beta route rather than an invalid real-axis completeness claim.

## What Changes

- Extend the existing Rust/Python windowed modal-basis workflow to the coupled family for supported finite anisotropic layers and isotropic exteriors.
- Reuse existing coupled discovery, branch evidence, homogeneous fields and bilinear basis normalisation; preserve separate root, field and normalisation failures.
- Document the lossless guided-enumeration restriction and direct lossy users to the complex windowed API without automatic window selection or lossy TE/TM labels.
- Qualify scalar reductions, the supplied rotated dielectric film and small-loss continuation with independent physical checks.

## Capabilities

### New Capabilities

- `complex-coupled-modal-basis`: window-scoped coupled modal bases with complex materials, explicit spectral sheets and independently fallible fields/normalisation.

### Modified Capabilities

None. Existing counted lossless guided enumeration and scalar basis contracts remain intact.

## Impact

Target implementation repository: lamina-mode, including lamina-py. Coordination artifacts live in this existing OpenSpec root. Baseline core0.2.6 (71598b0), mode0.4.0 (6b9b783). No mandatory Green dependency, new Maxwell implementation, proprietary benchmark or general modal API refactor. The separately investigated rotated dielectric directional-split failure must be resolved or explicitly excluded from qualification before declaring the supplied fixture supported.
