# Fields of weakly leaky slab modes

A silicon film over a finite silica buffer can support a mode whose field is
confined near the film but tunnels into a silicon substrate. Removing the
substrate changes the eigenproblem. Keep the physical stack and request
finite-distance field recovery explicitly:

```python
basis = lamina.modal_basis(
    stack, wavelength_m, "TE", chart_window,
    finite_distance_fields=True,
)
profile = basis.profile(0, z_m)
print(profile.field_qualification)
```

The default remains strict recovery. Its local outgoing-boundary check can fail
when the substrate amplitude is tiny and the rounded complex propagation
constant cannot resolve the leakage accurately. The opt-in policy recovers
finite-distance fields and returns separate evidence; it does not certify the
relative accuracy of the attenuation constant or lifetime.

## Reconstruction

Use exp(i beta x - i omega t), with z increasing from the left to right exterior.
The scalar TE/TM equations are exact reductions of planar Maxwell equations,
not an effective-index approximation. For TE, phi=Ey and p=mu; for TM,
phi=Z0 Hy and p=epsilon. In a homogeneous isotropic region,

\[
 \phi''+\kappa^2\phi=0,\qquad
 w=\frac{\phi'}{p k_0},\qquad
 \kappa^2=\epsilon\mu k_0^2-\beta^2.
\]

The outward conditions are w=-i kappa phi/(p k0) on the left and the opposite
sign on the right. Evaluate two outgoing rays using the existing core backend:
one in the original stack, the other in the reflected stack. Under z reflection,
E transforms as (Ex,Ey,-Ez), and Z0 H as (-Z0 Hx,-Z0 Hy,Z0 Hz).

At an interior interface let l and r be their tangential vectors. Match by

\[
 a=\frac{l^\dagger r}{l^\dagger l},\qquad
 \eta=\frac{\|a l-r\|_2}{|a|\|l\|_2+\|r\|_2}.
\]

The implementation rescales the vectors before forming this expression. It
chooses a deterministic interface independently of the requested samples,
using the product of the separately scaled ray norms. Use a*l below that
interface and r above it, retaining the right core seed gauge. The small
matching defect is an approximation at the retained rounded spectral point;
it is not evidence of an exact eigenfunction at that point.

A small eta alone does not discriminate incoming from outgoing weak leakage.
The exterior sheets are checked separately against the locally propagating or
decaying sector at real beta. The original characteristic and local boundary
residuals remain in the returned evidence, not replaced by eta.

## Supported domain and evidence

The initial finite-distance path supports positive-index, lossless, structurally
isotropic stacks at positive real frequency, open on both sides, with at least
two finite layers and outgoing exterior sheets away from radiation thresholds.
For each exterior the real-beta threshold test is
`abs(epsilon*mu*k0**2 - Re(beta)**2) > 1e-10*(epsilon*mu*k0**2 + Re(beta)**2)`.
Above the propagating threshold require Re(kappa)>0; in the evanescent sector
require Im(kappa)>0. The supplied complex roots are retained throughout.
It explicitly rejects unsupported materials, terminations and sheets. Existing
strict scalar and tensor capabilities retain their previous support envelopes.

`field_qualification` reports the matching interface, matching residual, both
one-sided boundary diagnostics and fresh characteristic values.
`leakage_accuracy="not_established"` applies even when the matching residual is
near machine precision. No growing tail is clamped, integrated as a convergent
physical power norm, or silently replaced by a bound mode. Modal-basis unit
self-pairing remains the existing unconjugated analytic continuation; it is
not a unit radiated-power or lifetime normalisation.

Rust uses cm and cm^-1 internally, with impedance-scaled magnetic fields.
Python uses m, rad/m, V/m and A/m. Returned electric and magnetic profile arrays
have shape (samples,3), complex128. Interface samples retain the existing
explicit `side` convention; normal E need not be continuous across dielectric
interfaces.

In Rust, select `FieldRecoveryPolicy::FiniteDistance` in
`FieldRecoverySettings`, or in `ModalBasisRequest.recovery`. `ModeFields` and
`ModalProfile` retain `FieldQualification`. The new policy is not eligible for
scalar pole normalisation; that method returns an explicit error. No new
physical-parameter derivative, PML or full-tensor qualification is implied.

## Validation and migration

The SOI reference has a 220 nm silicon film, 1.49 micrometre BOX, silica top
cladding, nSi=3.476 and nSiO2=1.444. Six TE/TM cases around 1.55 micrometres
are checked against an independent scalar Maxwell calculation converged at
50/80/120 decimal digits with mpmath 1.3.0. The checked-in fixture uses the
120-digit fields, including longitudinal components. Production evaluation
uses binary64 and has no arbitrary-precision dependency. Wrong-sheet and
off-root controls test the separate eligibility and matching checks.

Release 0.4 adds `policy` and `relative_matching_limit` to the Rust settings
struct: use `..FieldRecoverySettings::default()` in existing struct literals.
Python's new keyword is optional. Strict records retain their previous form;
finite-distance records carry explicit additional qualification. This is an
independently versioned mode release; existing Green/radiation APIs are unchanged.

To regenerate the independent Python fixture in a research environment, install
`mpmath==1.3.0` and run `python tests/reference/generate_soi_fields.py`. It imports
no Lamina code, solves the unsquared secular equation at 50/80/120 digits and
reconstructs all six components through independently matched exponentials.
The production package does not require mpmath.
