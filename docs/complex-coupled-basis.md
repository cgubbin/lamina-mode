# Complex modal bases

Loss makes the propagation constant complex. For fields proportional to

\[
\mathbf E(x,z,t)=\mathbf e(z)\exp(i\beta x-i\omega t),
\]

positive Im(beta) describes attenuation towards positive x. Real, counted guided enumeration retains its lossless eligibility requirements. Use `modal_basis` with an explicit complex window for lossy structures.

## Scalar and coupled families

Use `family="TE"` or `"TM"` for separable stacks. Use `family="all"` for the coupled electromagnetic problem; a hybrid mode does not acquire an exact TE/TM label.

The initial coupled envelope is reciprocal passive positive-real-part finite constitutive tensors with nonsingular longitudinal components and two lossless isotropic open exteriors. Closed walls, coupled PMLs, active and nonreciprocal tensors, and lossy exteriors have explicit unsupported diagnostics. The supplied chart must exclude its coordinate branch points and radiation thresholds. Spectral discovery uses the existing unsplit Transfer4 matching characteristic, while field recovery uses Scatter4. This preserves analyticity across finite-layer directional-group meetings, but does not remove transfer conditioning limits: thick or strongly evanescent windows can fail or remain unresolved.

See [the executable example](../lamina-py/examples/complex_window_basis.py) for scalar and tensor films. Python lengths are metres and beta is rad/m. Rust physical spectral coordinates use cm^-1 with `Length` conversions; the exterior chart coordinate is dimensionless.

`status`, `expected`, `found` and `unresolved` must be read together. A complete result reconciles discrete poles inside this finite window on the declared sheet. It does not establish a complete radiation basis or an exhaustive physical spectrum.

## Fields and the basis scale

`basis.field_arrays(z_m)` returns complex128 electric and magnetic arrays of shape `(modes, samples, 3)`, in V/m and A/m. Interface samples default to the +z trace; choose `side="-z"` for the other directed trace.

Modal-basis scaling uses the unconjugated symmetric bilinear form

\[
B(a,b)=\frac14\int
  (\mathbf E_a\times\mathbf H_b+\mathbf E_b\times\mathbf H_a)
  \cdot\hat{\mathbf x}\,dz.
\]

Isolated profiles are scaled to `B(f,f)=1 W/m`, including the analytic exterior tails. This is not Hermitian unit-power, energy or resolvent normalisation. In a lossy system it does not define a nonnegative physical power. Physical coupled pole normalisation remains explicitly unavailable through the scalar pole-normalisation API.

Near-degenerate modes retain grouping evidence. A group can use linear combinations for a conditioned bilinear basis; do not interpret each grouped profile as a uniquely tracked individual eigenfield. Coupled general overlap, projection and sensitivity operations are not implied by the availability of coupled fields; operations retaining scalar assumptions keep their unsupported diagnostics.

## Accepted roots when postprocessing fails

Root discovery, field recovery and normalisation can fail independently. A coupled `FieldsFailed` or `IntegrationFailed` exception exposes `error.partial_basis`, retaining accepted roots, counts, unresolved coverage and branch provenance. Its `field_arrays` returns arbitrary-seed fields, with no normalisation claim.

Stored field acceptance limits remain in force. An explicit `characteristic_limit` override requests a different field check at the same retained roots; it neither changes nor re-refines their spectral coordinates. A successful override is not a new scientific qualification of a failed mode. No zero or NaN normalisation is substituted.
