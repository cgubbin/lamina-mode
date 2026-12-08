# Design

## Context

See proposal.md and the retained [investigation](investigation.md). At mode 040df722, refinement accepts characteristic magnitude and Newton correction against the active evidence limits (`src/refinement.rs:282`), including a derivative-verified roundoff-floor path (`:392–435`), while field recovery separately checks a relative outgoing-boundary defect (`src/api/fields.rs:108`). Basis construction propagates failure before self-pairing classification (`src/api/basis.rs:1263`); Python correctly translates it to FieldsFailed. This is an observed acceptance/qualification mismatch, not yet a demonstrated defect in either policy.

The public deck is silicon index 3.476, oxide 1.444, 220 nm silicon core, 1.49 um oxide buffer over silicon substrate, oxide upper exterior; wavelength is 1.55 um divided by 0.95/1/1.05. TE failures span 3.85e-4–8.12e-3. TM0.95 succeeds; TM1 and TM1.05 fail at 3.54e-8 and 1.64e-7, versus a 1e-8 limit. Existing open-slab tests cover leaky ladders, sheet selection and continued pairing, but not this precision-sensitive deck.

## Goals / Non-Goals

Goals: distinguish incorrect roots, cancellation, sheet errors and reconstruction limitations; preserve exact accepted-point association; qualify scientifically recoverable cases and explicit unresolved cases with reproducible evidence.

Non-goals: automatic tolerance relaxation, partial bases, modal adjoints, divergent-tail physical integrals, new tensor/exterior support, production arbitrary precision or broad reworking of root acceptance. The walled reduced investigation proceeds independently.

## Decisions

1. Use an independent scalar TE/TM secular and boundary-matching calculation, with the same exp(i beta x-i omega t) convention, SI inputs and explicitly continued outgoing exterior sheets. Implement its research arithmetic separately from Lamina jets and characteristics. Escalate precision at least twice (for example 50/80/120 decimal digits) and verify convergence of both real and imaginary beta, unsquared outgoing relations and interface fields. A small relative error in real beta cannot certify leakage. Use a pinned research-only arbitrary-precision environment; adding a production dependency needs review.
2. Preserve characteristic/discovery evidence separately from physical boundary evidence. Compare Transfer2/Scatter2 only in conditioned regimes. Probe neighbouring representable chart and physical coordinates; record projection, branch and residual changes. Small Im(kappa)/Re(kappa) alone does not establish proximity to a branch-point singularity. If high-precision and f64 projections differ, report that floor instead of repeating Newton steps indefinitely.
3. Diagnose each of six cases, with explicit off-root and wrong-sheet controls. Validate homogeneous fields under one common complex gauge at finite distances on both sides of interfaces; growing leaky tails are not clamped or treated as square integrable. The 1e-8 field boundary gate stays unchanged. Recovery does not silently refine, switch backend or replace an accepted point.
4. Keep current typed whole-request failure and Python mapping. An accepted root need not qualify for fields; a boundary failure is not the same as ill-conditioned modal self-pairing. Preserve raw evidence and classify unresolved numerical support in documentation. If resolution needs a new public qualification record, partial basis policy, threshold policy or numerical kernel correction, stop at the diagnostic gate and update this proposal with the demonstrated mechanism before production work.
5. Run focused Rust/Python regressions for successful and failed qualification, preserving the successful TM0.95 case and existing guided/open/walled controls. Keep high-precision oracle generation outside normal runtime; checked-in reference values need precision provenance and uncertainty, not opaque expected numbers.
6. Record current six-case calls/time, then diagnostic overhead and applicable tests on the same environment. The qualification package adds no runtime work to production recovery. Verify that fact with unchanged production source hashes; any later patch needs explicit performance gates based on measured baseline. Do not mandate a noisy wall-clock ratio or rerun global searches as hidden recovery.

## Risks / Trade-offs

- A reference may reproduce the same sheet mistake → independent continuation, unsquared relations and wrong-sheet controls.
- Leakage below representable precision → explicit unresolved status; no promise all six cases must succeed in f64.
- A proposed threshold fix conceals TE mismatch → keep the existing limit and report TE/TM separately.
- Upstream main changes → pin wheel hash, source tuple and environment, and inspect source changes before porting tests.

## Migration Plan

This package first returns diagnosis, independent oracles and regression evidence for review. Existing production APIs and errors remain compatible. Any production correction is a subsequent reviewed amendment, not an automatic second stage. No commit, push, issue comment or release is authorised by this proposal.

## Source audit correction — 2 December 2026

The original investigation inspected the base evidence constructor but omitted
the floor-qualified acceptance path. The full source uses a central-difference
derivative check before raising the residual limit to
`64*epsilon*|Fprime|*max(|z|,1)`, and reapplies that floor to fresh evidence.
The research calculation therefore diagnoses compatibility of this declared
precision floor with independent field qualification, rather than assuming the
floor logic is absent. A large boundary residual divided by a tiny outgoing seed
is not by itself evidence of a large global/interior field error; retain both
absolute and local-relative errors under the same field gauge.

## Authorised correction design — 8 December 2026

This amendment supersedes the diagnostic-only production restriction after explicit maintainer acceptance of the proposed finite-distance recovery direction. Keep the strict default and its boundary and characteristic gates unchanged. Introduce FieldRecoveryPolicy::{Strict, FiniteDistance} and explicit FieldQualification evidence in ModeFields; opt-in fields are not a leakage certificate.

For an isotropic open stack reflect z about the total thickness, swap exterior materials and supplied roots, and reverse finite layers. Evaluate the same core scalar backend on the original and reflected stacks. Transform reflected E by (Ex,Ey,-Ez) and reflected impedance-scaled H by (-Hx,-Hy,Hz). Match the tangential vectors at a physical interior interface using a complex least-squares scalar, and join the left outgoing ray below that interface to the right outgoing ray above it. Choose a deterministic, sampling-independent interior interface maximizing the product of the independently scaled ray norms. Retain the original right seed gauge. Report the matching residual, selected interface, both original local boundary diagnostics and fresh characteristics. Do not overwrite those diagnostics with the interior residual.

Only structural isotropy, open ends, at least two finite layers, positive real constitutive entries at the real operating frequency, and locally outgoing exterior roots are initially eligible for the finite-distance path. Propagating exterior branches require positive real outgoing kappa; evanescent branches require positive imaginary kappa. Threshold and ambiguous cases fail explicitly. The retained root is never replaced. An interior mismatch must meet a separate 1e-8 field-matching limit; wrong-sheet checks remain separate because small interior residual alone cannot discriminate weak leakage.

Fixed-beta finite-distance reconstruction remains approximate at a rounded spectral point. It does not establish relative accuracy of Im(beta), square-integrability of leaky tails or a converged global modal expansion. No PML, full-tensor, dispersive derivative or modal-sensitivity support is inferred. Strict methods and published direct Green/radiation APIs retain their contracts.

### Container prerequisite discovered during implementation
Core exposes field inspection and a shared-vector map, but its electric/magnetic pair constructor is private. Add public `ElectromagneticFields::from_parts(electric, magnetic)` to assemble the independently reconstructed vectors without relying on closure call order. This is an additive value-container API only: no Maxwell operator, normalisation, sampling or numerical convention changes. Release core 0.2.6, then consume that published version. The mode settings additions require mode/Python 0.4.0 with migration guidance.
