# From physical parameters to observable derivatives

The derivative does not stop at the dispersion relation or scattering matrix. Lamina propagates derivative information through the calculation of the quantities we normally want to plot or optimise: complex amplitudes, power, fields and supported layer integrals.

A useful way to read the calculation is

$$
p\longrightarrow
(k_0,\beta,\boldsymbol\varepsilon,\boldsymbol\mu,d)
\longrightarrow\text{propagation and interfaces}
\longrightarrow\text{scattering solution}
\longrightarrow Q.
$$

The physical meaning and units of p are set at the input. Derivatives of the spectral coordinate include the coordinate transformation; material dispersion enters when the constitutive model is evaluated. Thickness changes enter the propagation and geometry. A modal perturbation has its own physical rate objects rather than a second independent electromagnetic parameter system in the design layer.

## Values travel with their derivatives

For a real parameter increment $h$, a second-order jet represents

$$
f(p+h)=f+f_p h+\tfrac12 f_{pp}h^2+O(h^3).
$$

The stored second component is the actual second derivative. Product rules then apply to scalars, sampled arrays and small matrices:

$$
(AB)_p=A_pB+AB_p,
$$

$$
(AB)_{pp}=A_{pp}B+2A_pB_p+AB_{pp}.
$$

A solve $CX=B$ differentiates as

$$
C X_p=B_p-C_pX.
$$

For a matrix propagator, noncommutativity matters. In general,

$$
\frac{d e^A}{dp}
=\int_0^1e^{(1-t)A}A_p e^{tA}\,dt,
$$

not $e^A A_p$. The small-matrix derivative machinery handles the propagation algebra rather than replacing it with scalar exponential rules.

These are forward-propagated derivatives of the numerical formulation. Finite differences are used in the examples as independent checks, not as the solver's differentiation algorithm. Their cost and scaling should not be described as reverse-mode or adjoint differentiation.

## Complex amplitudes and real power

For a scalar, flux-normalised reflection amplitude $r$, with $R=|r|^2$,

$$
R_p=2\operatorname{Re}(r^*r_p),
\qquad
R_{pp}=2\left(|r_p|^2+\operatorname{Re}(r^*r_{pp})\right).
$$

The squared-gradient term is easy to miss when taking a second derivative. More generally, a real quadratic observable $Q=\mathbf u^\dagger W\mathbf u$ has

$$
Q_p=2\operatorname{Re}(\mathbf u^\dagger W\mathbf u_p)
+\mathbf u^\dagger W_p\mathbf u
$$

for Hermitian W. Flux weights and incident normalisation can themselves depend on the parameter. In a coupled or oblique problem, taking the unweighted norm of a Jones matrix column is not a universal power formula. Core's power projection uses the channel fluxes and their derivatives.

This distinction is also why real-parameter and holomorphic differentiation are separate policies. A complex spectral characteristic may be holomorphic on its chosen chart. A measured power containing a complex conjugate is not a holomorphic function of a complex frequency.

## Differentiate the quantity you intend to use

The public scalar response API makes the order explicit:

```rust
let response = RealAxisEvaluator::new(Scatter2::new()).evaluate_second(
    input,
    &stack,
    Polarisation::TransverseElectric,
    Parameter::LayerThickness(FiniteLayerIndex::new(0)),
)?;
let power = response.power(IncidentSide::Left)?;
let reflectance = power.value().reflectance()[()];
let slope = power.first().reflectance()[()];
let curvature = power.second().reflectance()[()];
```

This excerpt is part of the complete [observable_curvature.rs](../examples/rust/examples/observable_curvature.rs) example. It checks both derivatives against independently evaluated neighbouring films and compares Transfer2 with Scatter2.

Coupled calculations retain the incoming-channel structure. The [full-tensor example](../tutorials/full-tensor-observables.md) uses the released first-order channel projections to obtain a Jones-amplitude rate, reflected/absorbed-power rates and an independently agreeing layer-absorption rate. Use the demonstrated channel-aware interface for that calculation; scalar response convenience shapes should not be assumed to apply unchanged to matrices of channels.

## Fields and spatial integrals

Field derivatives include the derivative of the solved amplitudes and the local reconstruction. An observation fixed in the laboratory differs from one attached to a moving material description. Integrated power, absorption or energy also involves the field product, constitutive weight and any moving integration boundary.

The [tracking tutorial](../tutorials/mode-tracking.md) checks normalised field rates and regional power rates. The [full-tensor tutorial](../tutorials/full-tensor-observables.md) checks power absorption obtained through the layer calculation against the external power balance. Modal pole normalisation is another derivative-dependent quantity: its operator derivative includes material dispersion and outgoing-boundary terms.

## Engineering chain rules

If an independent variable x changes several physical thicknesses,

$$
\frac{dQ}{dx}=\sum_i\frac{\partial Q}{\partial d_i}\frac{dd_i}{dx}.
$$

A nonlinear parameterisation adds its curvature at second order:

$$
\nabla_x^2 Q
=J^{\mathsf T}\nabla_d^2 Q\,J
+\sum_i\frac{\partial Q}{\partial d_i}\nabla_x^2 d_i.
$$

The design layer composes these quantities and availability information. A missing Hessian term is not zero. The [multilayer comparison](../tutorials/layer-design.md) shows shared bilayers, supercells and independent thicknesses under one objective, including the actual first-order solve count.
