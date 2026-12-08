# Investigation provenance

The 2 December investigation below records the pre-correction diagnosis.
The current implementation and independently reproducible public reference
are described in [validation.md](validation.md),
[the consumer contract](../../../docs/finite-distance-fields.md) and
`tests/reference/generate_soi_fields.py`. Historical local paths below identify
the original research packet, not runtime or test dependencies.

# lamina-mode #68: bounded issue investigation

Issue: https://github.com/cgubbin/lamina-mode/issues/68 (updated 2 December 2026).
Authenticated GitHub queries found no open issues in lamina-core; this is the
singular open Lamina issue located in the ecosystem search. No issue comment,
production source, OpenSpec artifact, development branch, commit or push was made.

## Revisions and reproduction

- Latest mode main inspected in a clean detached clone:
  `040df722bf490b5f87356f8d31e16979e6c7517b` (0.3.0),
  `/tmp/lamina-issue68-20261202`.
- Latest core main remains `31d8f0fae5075d2ee08d789f5e93556fc0976e60` (0.2.2).
- Original development mode HEAD is older
  `532e8816da935e1a46538337f73e31b70cdda9b8`; it was not merged or modified.
- Reproduction uses the actual published lamina-py 0.3.0 Linux abi3 wheel,
  downloaded and unpacked under `/tmp/lamina-issue68-wheel`, not installed over
  the existing environment. Wheel SHA256:
  `6e3a821d0e5d07791e872ab48aaac202b0d198ab13008782ed7d283221de7185`.
- Six-case script: `reproduce.py`; complete exceptions and accepted-point evidence
  are retained in `results.json`. The six cases ran in under a second total.
  No broad suite was run.

Geometry is the public issue deck: silicon n=3.476, oxide n=1.444, 220 nm Si core,
1.49 um oxide buffer over semi-infinite silicon, oxide upper exterior. Wavelength
is 1.55 um divided by the frequency factor. Search uses the bound-slab beta to
centre the public chart-covering request on improper/proper sheets.

| Family | Frequency factor | Boundary defect / result | Limit |
| --- | ---: | ---: | ---: |
| TE | 0.95 | 3.8494342128721004e-4 | 1e-8 |
| TE | 1.00 | 3.794725615746331e-3 | 1e-8 |
| TE | 1.05 | 8.120663434311809e-3 | 1e-8 |
| TM | 0.95 | succeeds: beta=7563628.670619586+0.2606356707492097i rad/m | unchanged |
| TM | 1.00 | 3.5361597985743794e-8 | 1e-8 |
| TM | 1.05 | 1.6410791162710425e-7 | 1e-8 |

The failure pattern matches the issue. Crucially, the TE defects are orders of
magnitude larger than the headline TM defect: this is not evidence that a modest
blanket threshold relaxation would recover scientifically acceptable fields.

## Source-grounded mechanism

At the mode revision above:

- `src/refinement.rs:282` checks characteristic magnitude and Newton correction
  against the current evidence limits. The base evidence constructor at `:277`
  initially has no floor, but **the acceptance path at `:392–435` can raise the
  residual limit to a derivative-verified roundoff floor**. It centrally checks
  the derivative (relative step 1e-8, agreement 1e-3) and uses
  `64*epsilon*|Fprime|*max(|z|,1)`. Raw TE exceptions contain nonzero floors
  around .007–.064. Root acceptance at that floor remains distinct from field
  qualification; this is not an absent-floor mechanism.
- `src/api/fields.rs:16` defaults the dimensionless boundary limit to 1e-8;
  `:108` explicitly rejects a recovered defect exceeding that limit. Recovery
  preserves the accepted point and typed `FieldRecoveryError::BoundaryDefect`.
- Core 0.2.2 `src/evaluate/complex_plane/unscaled.rs:162` forms the seed scale
  from the outgoing boundary relation and `:166` divides the boundary residual
  by that scale. This is not the same gauge or criterion as the discovery
  characteristic acceptance.
- Mode `src/api/basis.rs:1263` requests seed fields and propagates any recovery
  error as `ModalBasisError::Fields`; the entire basis construction therefore
  stops before self-pairing classification.
- `src/api/basis.rs:1328`/`:1334` uses `Normalisation::IllConditioned` only for a
  successfully recovered mode's self-pairing ratio. This does not cover an
  unresolved boundary recovery.
- `lamina-py/src/basis.rs:133` maps `ModalBasisError::Fields` to the Python
  `FieldsFailed` exception. Thus current exception behaviour follows the source
  contract; returning a partial/unresolved basis would be a deliberate API change.

## What is established and what remains uncertain

Confirmed: reproducible field-recovery failure in the released scalar open-stack
path, and a root-acceptance/field-acceptance mismatch. Current error propagation
is intentional in code, not a newly identified accidental exception translation.

Unresolved: whether each failed case is primarily characteristic cancellation,
chart-to-physical representability, unstable seed reconstruction, sheet handling,
or an inadequately refined/incorrect accepted root. Closeness of Im(kappa) to zero
relative to Re(kappa) is not alone a proof of a nearby square-root branch-point
singularity. Further Newton updates in f64 are not guaranteed to refine past a
representability floor. No root-cause or conditioning-based relaxation is proven.

No broad accepted scientific group should be reopened on this evidence. Use a
focused scalar issue package; the existing coupled-characteristic and coupled
residue proposals do not directly specify this six-case open scalar defect.

## Recommended focused OpenSpec package

Proposed name: `qualify-weakly-leaky-modal-field-recovery` (not authored here).

First diagnostic task: compare the six reported roots and outgoing boundary
relations against an independent high-precision scalar slab secular calculation,
with explicit improper/proper sheet continuation. Compare core Transfer2 and
Scatter2 only where transfer is conditioned, and perturb to neighbouring
representable chart/physical coordinates to estimate the residual floor. Diagnose
TE separately from TM before choosing a fix.

Scientific acceptance:

1. Independently verify beta (including its small imaginary part), sheet, field
   boundary continuity and outgoing relations for each of the six cases; retain
   all errors and precision controls. Do not validate leakage from relative real
   beta accuracy alone.
2. A recovered field must still pass the existing 1e-8 boundary gate unless a
   separately justified, reviewed conditioning policy replaces it. No arbitrary
   relaxation; retain wrong-sheet and deliberately off-root negative controls.
3. If precision cannot support recovery, return explicit numerical-unresolved
   evidence rather than pretending to have a valid field. An API choice to retain
   an accepted point in a partial basis needs review; do not disguise boundary
   failure as small self-pairing/normalisation degeneracy.
4. Preserve guided, walled/PML, existing open leaky and successful TM0.95 cases,
   root/count evidence, conventions and typed failure causes. Add focused Rust
   and Python regressions, not a broad refactor.
5. Record extra characteristic/field evaluations and wall time against the current
   six-case baseline; no silent repeated global searches or blanket precision tax
   on well-conditioned cases. Any higher-precision dependency requires explicit
   scope/engineering review.

The immediate decision is how unresolved field qualification is represented
(typed whole-request failure remains valid current behaviour; optional per-mode
qualification would be a new contract). Numerical diagnosis should precede that
choice and any threshold change.

## Effect on the current reduced investigation

Separate, not a demonstrated blocker. The present reduced reference is a lossless
walled cross-section, and the retained slab-informed seed basis is walled. Neither
requires improper-sheet substrate leakage or divergent open tails. The issue will
matter for future open/leaky local-mode bases and modal adjoints, so it should be
tracked explicitly without blocking the present value-level reference gate or
requiring generalisation of every basis API.

## Correction — 2 December 2026

The initial read-only audit described only the base evidence constructor and
implied the accepted path lacked a residual-floor estimate. That implication was
incorrect: the full path explicitly verifies and applies a roundoff floor before
fresh acceptance. This correction preserves the distinction between base and
floor-qualified acceptance and does not imply the recovered fields qualify.
Large local boundary defects also must not be equated with global field error: a
small exterior seed can strongly amplify their relative normalisation. The
independent oracle will report absolute residual, outgoing seed and common-gauge
interior/interface error separately.

## Completed diagnostic checkpoint — 2 December 2026

The [source-pinned high-precision diagnosis](../../../delivery/2026-12-02/issue68/DIAGNOSIS.md)
and [replay packet](../../../delivery/2026-12-02/issue68/README.md) now supersede
the initial hypotheses above. Classification: reproduced numerical limitation
and root/field qualification-policy mismatch; no production defect or safe
threshold-only fix demonstrated. Five public failures remain. Common-gauge TE
global field errors are about4e-10–2e-9 despite much larger local relative
outgoing defects; tiny seed normalisation explains that distinction. The
diagnostic implementation is complete, but future policy/API/precision changes
and any numerical production correction still require human review.
# Revalidation — 8 December 2026

Released lamina-py 0.3.1 still reproduces the six-case public SOI result:
five field-recovery failures and one successful case. Current mode main is
8ca55b8a91fcabade065a33ea32592aff719bf56. See
[the preserved revalidation report](../../../delivery/2026-12-08/leaky-fields/REPORT.md).

A new independent two-sided scalar matching experiment obtains near-machine
precision interface residuals at the five failing retained signatures, but its
wrong-substrate-sheet negative controls also have tiny TE interface residuals.
Consequently interior matching residuals must not silently replace the existing
outgoing qualification. No production correction or policy change was made.
The design's decision-4 review gate remains in force. An explicitly qualified
finite-distance recovery API is a proposed next action, not implemented support.

