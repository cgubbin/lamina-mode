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
