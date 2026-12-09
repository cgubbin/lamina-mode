# Design

## Context

See proposal.md. Source pins are core71598b0 (0.2.6) and mode6b9b783 (0.4.0). In mode src/api/basis.rs, solve rejects ModeFamily::All, constructs a Scatter2 InPlaneProblem, and uses scalar pml_sides. Search helper aliases also name Scatter2. The public backend generic on recovery alone does not make discovery coupled. Python lamina-py/src/basis.rs wraps that same route. Existing ModeFamily::channel already maps All to Channel::Coupled. Existing coupled guided enumeration in src/api/hybrid.rs uses different Hermitian eligibility. Underlying InPlaneProblem supports the coupled Maxwell formulation.

## Goals / Non-Goals

Goals: add a consistent windowed coupled basis using existing continuous physics, with root evidence surviving unavailable field or normalisation operations.

Non-goals: remove Hermitian enumeration guards, auto-invent a finite lossy search window, define an ordering of every physical complex mode, promise TE/TM labels for hybrid modes, generalise every modal/PML/overlap API, or implement a new normalisation formula.

## Decisions

1. Keep real guided enumeration intact. Select ModeFamily::All/family='all' for coupled complex windows. Existing TE/TM calls keep separable semantics. Public examples explain why loss introduces complex beta and attenuation rather than real-axis guided modes.
2. Reuse the coupled problem/domain/search/accepted-point infrastructure with Scatter4; permit conditioned Transfer4 as an explicit reference/recovery choice under existing conventions. Extract only small search helpers needed by both scalar and coupled routes. No replacement of polynomial projectors or Maxwell operator.
3. First supported envelope: reciprocal passive finite dielectric tensors (including the supplied Rz rotated dielectric plus i*loss*I), nonsingular longitudinal constitutive components, lossless isotropic dielectric exteriors, isolated simple beta poles on supported explicit sheets away from thresholds. Broader nonreciprocal, active, lossy exterior or coupled PML support is not implied. Reject unsupported combinations explicitly. This is a bounded first release, not a limit of the underlying Maxwell equations.
4. Reuse accepted-point homogeneous fields and existing propagation-pole pairing/normalisation with full exterior terms where qualified. Reciprocal/bilinear pole pairing is not a Hermitian energy norm or a unit real guided power. Audit each existing basis operation before enabling it; retain unsupported diagnostics rather than silently using scalar overlap machinery. Do not make overlap/sensitivity generalisation a release prerequisite.
5. Preserve current scalar records. Add coupled representation only where a scalar assumption cannot express the result, with explicit serialization compatibility tests. Root acceptance, arbitrary-gauge recovery and normalisation must remain distinguishable in both languages.
6. Validation tolerances fixed before implementation: independent scalar beta agreement <=1e-8 relative; qualified rotated-film roots <=1e-8 relative against independently constructed boundary matching; scaled Maxwell/interface residuals <=1e-7 on conditioned cases; gauge-aligned field relative error <=1e-6 away from nodes with a reference-scaled absolute floor; residue/normalisation comparison <=1e-5 in a resolved offset window. Independent reference refinement must contribute <=one tenth of the tested tolerance. Report conditioning and exclusions rather than relax tolerances after a failure.
7. Record construction, discovery, normalisation and sampling costs separately. Correctness is the gate; no unsupported MPB speed target or broad performance refactor is bundled.

## Risks / Trade-offs

- Coupled field recovery currently fails the supplied lossless rotated dielectric fixtures -> track the independent investigation and resolve the demonstrated failure before declaring those lossy continuations qualified. Do not truncate the stack.
- Normalisation or scalar basis records may assume separability -> adapt only necessary records and operations, preserve explicit unsupported methods, and stop for review if the existing physical primitives cannot satisfy the contract without broader scientific work.
- Complex contours can encounter representation singularities -> retain domain safeguards, counts and unresolved regions; a finite sample does not establish analyticity.
- Loss shifts roots outside a user window -> provide explicit examples and coverage diagnostics, not silent expansion.

## Migration Plan

Implement on an isolated branch in lamina-mode after review. Preserve scalar behavior and released APIs, qualify default and optional compiler configurations and clean wheels through established gates, then PR-only integration. Any core correction is a separately scoped PR/dependency. No release or merge is authorised by this proposal alone.

## Approved scope clarification

The user accepted keeping physical coupled pole normalisation as a subsequent bounded extension. The present feature qualifies the existing bilinear basis scale and retains the explicit CoupledChannel physical-pole failure. Reuse is from core, not a mode-to-Green production dependency. Physical Green source/reconstruction maps remain in Green.

Scalar field recovery uses ModalFieldBackend, while existing coupled full-vector recovery uses ModalDerivativeBackend. Add coupled counterparts returning the same basis/field representations and dispatch the existing Python modal_basis API by family. Preserve existing scalar generic bounds rather than require broad upstream trait generalisation.

If coupled postprocessing fails, return an owned partial-discovery error containing every accepted ModePoint, expected count, unresolved cells and source window, plus the original typed error. Python exceptions expose an explicitly unnormalised partial basis whose raw field arrays can be recovered at the retained points. Never fabricate a zero/NaN self-pairing or relabel arbitrary seed fields as unit-normalised.

## Approved complex-search policy correction (2026-12-08)

The additional synthetic fixture has two physical roots: the independent unsplit Maxwell determinant gives winding 2 on the unchanged chart rectangle at 128, 256, 512 and 1024 nodes per edge. Transfer4 agrees; the continued Scatter4 characteristic gives count 3 and an unresolved cell containing finite-layer directional-group meetings. Those internal directional decompositions are not a valid globally analytic characteristic on this domain.

Use the existing unsplit Transfer4 matching characteristic for the new coupled windowed search, independently of the caller-selected recovery backend. Keep scattering field recovery. Do not combine counts or choose a count by successful postprocessing. Transfer evaluation failures remain explicit failures or unresolved coverage through existing search diagnostics. Thick or strongly evanescent windows may consequently remain unsupported by this reference search; no stable globally analytic scattering characteristic is claimed. Existing scalar searches are unchanged. This policy was explicitly approved after presenting the independent two-root evidence.

Evidence: delivery/2026-12-08/complex-coupled-basis/count-discrepancy/.
