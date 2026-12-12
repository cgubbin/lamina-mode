# How accurately is a mode resolved?

A counted mode and a useful attenuation estimate are different results. A basis
can contain every accepted discrete root in its search window while a small
imaginary part remains numerically unresolved.

For fields proportional to $e^{i\beta x-i\omega t}$, a forward mode has

$$
P(x)=P(0)\exp[-2\,\operatorname{Im}(\beta)x].
$$

A small error in the full complex propagation constant can therefore be a large
relative error in attenuation. Use a component assessment when that distinction
matters:

```python
quality = basis.beta_accuracy(
    mode_index=0,
    relative_tolerance=0.01,
    absolute_tolerance_rad_per_m=0.0,
)

try:
    beta_imag = quality.imaginary.require_value()
except lamina.AccuracyUnavailable:
    print("Attenuation is unresolved at the requested accuracy.")
```

This does not alter the root or the basis. `mode.beta_rad_per_m` and `mode.n_eff`
remain the raw numerical point values. `basis.is_complete` retains its count and
normalisation meaning; it is not a certificate for every component or a claim
that discrete modes span the radiation continuum.

## Reading the assessment

`quality.real` and `quality.imaginary` each contain the signed component, an
absolute numerical indicator in rad/m, the requested tolerance, and a status:

- `estimated_resolved`: the indicator meets the requested tolerance.
- `unresolved`: it does not; `require_value()` raises `AccuracyUnavailable`.

The criterion is

$$
\eta_\beta\le a_{\rm tol}+r_{\rm tol}|\beta_j|,
$$

for the selected real or imaginary component $\beta_j$. The same conservative
indicator is used for both components. A relative indicator is absent at zero
or when the ratio is not representable. An explicit absolute tolerance can be
useful near zero; it expresses the caller's requirement rather than changing the
computed value.

## What the indicator measures

For the characteristic $F$ and physical derivative $F_\beta$, the assessment uses

$$
\Delta\beta=F/F_\beta,\qquad
\eta_\beta=\max\left(|\Delta\beta|,
F_{\rm floor}/|F_\beta|\right).
$$

The floor is retained from derivative-checked root refinement, and the physical
derivative uses the accepted point's source backend and branches. A raw
characteristic magnitude alone is not a physical error measure.

This is an empirical numerical indicator, **not a rigorous error bound**. It may
conservatively reject a small component. Missing floor evidence, an unsupported
coordinate, a branch threshold, or an unusable physical derivative makes the
assessment unavailable and raises `AccuracyUnavailable`; none is converted to
zero or a successful assessment.

The report retains its numerical evidence and round-trips independently through
`quality.to_json()` and `lamina.BetaAccuracy.from_json(...)`. Existing basis JSON
is unchanged. One assessment supplies both component checks without a new search.

The method applies to fixed-frequency propagation-constant roots with supported
physical beta derivatives. It does not assess complex-frequency poles. Field
reconstruction and normalisation retain their separate qualifications. In an
absorbing stack, imaginary beta includes material loss; this assessment does not
separate absorption from radiated power.

## Refining a weak imaginary component

When accurate attenuation matters, request physical-coordinate refinement:

```python
finished = basis.refine_beta(0)
print(finished.n_eff)
beta_imag = finished.imaginary.require_value()  # rad/m
```

This is an explicit extra calculation. It returns a corrected propagation
constant and its own evidence, leaving `basis.modes`, the source search and
existing basis records unchanged. `finished.original_beta_rad_per_m` retains
the starting value. Use the finished coordinate for an attenuation calculation;
existing field and normalisation APIs retain their separate qualifications and
continue to use the original basis points.

The initial support is isolated fixed-frequency scalar modes of lossless
isotropic open stacks, including eligible separable modes discovered on the
coupled channel. Genuinely coupled tensor stacks, closed boundaries, singular
matching charts and unresolved component accuracy raise `RefinementFailed`.
No radiation, residue or field normalisation accuracy is inferred from the
coordinate result.

The calculation matches continuous scalar Maxwell states in a finite layer.
For an evanescent segment it retains the exponentially small correction to the
limiting state ratio explicitly, instead of subtracting nearly equal phase
terms. Physical beta derivatives propagate through the same calculation as
jets. Two fixed matching locations provide a stability check; their agreement
is evidence, not a rigorous error bound. An explicit location can be supplied
with `matching_z_m`; it stays fixed throughout the iterations. The algorithm
does not silently move away from a singular requested location.

For positive lossless materials with two decaying exterior branches, the
bound-state problem is self-adjoint and beta is real. Such a result explicitly
reports `real_axis_enforced=True`. This restriction is not applied to a leaky
mode with a propagating exterior channel.

The result has a separate `lamina.physical_beta_refinement` record:

```python
text = finished.to_json()
again = lamina.BetaRefinement.from_json(text)
assert again == finished
```

The record retains the source backend/channel, native coordinate and its units,
original characteristic evidence, exterior roots, matching locations,
convergence work and conditioning indicators. Source characteristic evidence
is not reused as an error bound for the physical matching calculation.
Deserialisation checks record consistency; it does not independently validate
the physical problem represented by a supplied record.
