## ADDED Requirements

### Requirement: Precision-qualified scalar leaky fields
Scalar weakly leaky field validation SHALL independently check propagation coordinates, ordered exterior sheets, outgoing relations and interface fields. The imaginary propagation coordinate SHALL have its own uncertainty evidence. Numerical root acceptance SHALL NOT imply successful field qualification.

#### Scenario: Accepted root fails outgoing recovery
- **WHEN** a root meets discovery tolerances but its reconstructed boundary defect exceeds the configured field limit
- **THEN** recovery retains the typed failure and source point without asserting valid fields or changing root/count evidence

#### Scenario: Six-case substrate leakage reference
- **WHEN** the public silicon/oxide substrate-leakage deck is evaluated for TE and TM at frequency factors 0.95, 1 and 1.05
- **THEN** each case has separately precision-converged scalar reference evidence or an explicit unresolved reference limitation, including leakage uncertainty and sheet checks

### Requirement: Representability limitations remain explicit
Field qualification SHALL preserve existing numerical limits unless a replacement policy is separately justified and reviewed. A representability floor SHALL remain a numerical limitation rather than an inferred physical degeneracy, zero field or silently relaxed acceptance criterion.

#### Scenario: Additional refinement does not improve physical coordinates
- **WHEN** chart refinement cannot produce more accurate representable physical coordinates and field recovery remains outside its limit
- **THEN** the limitation and available raw evidence remain explicit without repeated unbounded refinement or silently replacing the source point

#### Scenario: Incorrect sheet or off-root control
- **WHEN** qualification encounters deliberately wrong exterior sheets or a sufficiently displaced root
- **THEN** independent outgoing/interface diagnostics expose the mismatch rather than accepting it through tolerance relaxation

### Requirement: Explicit finite-distance recovery
An opt-in finite-distance policy SHALL retain accepted spectral coordinates and supplied outgoing exterior roots, reuse existing continuous Maxwell field evaluation, and return separate matching and strict-boundary evidence. Strict defaults SHALL remain unchanged. Unresolved leakage SHALL be explicit and SHALL NOT be promoted to accurate attenuation or lifetime.

#### Scenario: Weakly leaky SOI fields
- **WHEN** a supported accepted SOI root fails the original strict boundary or characteristic gate and finite-distance recovery is explicitly requested
- **THEN** conditioned two-sided fields are available when the independent matching gate passes, together with unresolved leakage evidence and original strict diagnostics

#### Scenario: Incorrect sheet or displaced root
- **WHEN** an input uses an incoming exterior sheet, an ambiguous radiation threshold, or a sufficiently displaced coordinate
- **THEN** the sheet eligibility or field-matching check rejects it independently rather than accepting a small global field residual alone

#### Scenario: Legacy strict behaviour
- **WHEN** no finite-distance policy is requested
- **THEN** the existing strict field-recovery gates, errors and numerical conventions are preserved

#### Scenario: Public workflow
- **WHEN** a consumer opts into finite-distance fields through Rust or Python modal basis APIs
- **THEN** the support envelope, profile evidence and distinction from leakage qualification are accessible without truncating the physical stack
