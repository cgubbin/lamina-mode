# Full anisotropy and the planar kernels

Uniaxial materials are convenient examples, but they are not the limit of the model. Lamina accepts full complex $3\times3$ relative permittivity and permeability tensors:

$$
\mathbf D=\varepsilon_0\boldsymbol\varepsilon\mathbf E,
\qquad \mathbf B=\mu_0\boldsymbol\mu\mathbf H.
$$

The tensors need not share principal axes. A principal-axis model and a rotation are useful ways to construct a tensor, not assumptions that every tensor must satisfy. General tensor input also distinguishes constitutive anisotropy from magnetoelectric coupling: these equations contain epsilon and mu, not additional E–H cross-response tensors.

## Four kernels, one physical stack

| Kernel | Formulation | Typical use |
| --- | --- | --- |
| `Transfer2` | Specialised 2×2 transfer | Isotropic and supported separable TE/TM problems |
| `Scatter2` | Specialised 2×2 scattering | The same reductions, including strongly evanescent or thick structures |
| `Transfer4` | Coupled 4×4 transfer | Full tensor response and hybrid fields where transfer evaluation is well conditioned |
| `Scatter4` | Coupled 4×4 scattering | Full tensor response and hybrid fields with stable directional scattering composition |

The specialised kernels remain useful. A diagonal or isotropic problem does not need to pay for a general coupled solve. Conversely, selecting TE in a stack that mixes the two families does not turn it into a scalar problem. Use the coupled channel and retain the polarisation conversion.

Transfer and scattering formulations express the same Maxwell boundary-value problem differently. Multiplying transfer propagators can amplify growing and decaying components over a thick structure. Scattering composition avoids carrying that same exponentially unbalanced global transfer product. This does not remove constitutive singularities or guarantee a well-conditioned solve in every material regime.

## Principal-axis models and general tensors

`PrincipalAxes::uniaxial` and `PrincipalAxes::biaxial` attach scalar constitutive models to crystal axes. Core's orientation maps those axes into the stack frame:

$$
\boldsymbol\varepsilon_{s}=R\boldsymbol\varepsilon_{c}R^{\mathsf T},
\qquad
\boldsymbol\mu_{s}=R\boldsymbol\mu_{c}R^{\mathsf T}.
$$

`ConstantTensor::new(epsilon, mu)` instead supplies both matrices directly. That is useful when the measured or specified tensors are already in the stack frame, or cannot be represented by one shared real principal-axis rotation.

The [full-tensor tutorial](../tutorials/full-tensor-observables.md) uses distinct, nondiagonal epsilon and mu matrices with absorption. The [rotated hyperbolic example](../tutorials/rotated-hyperbolic.md) uses dispersive principal-axis models whose eigenvalues have opposite signs. These exercise different parts of the same constitutive interface.

## Indefinite materials and spectral searches

For a uniaxial medium with optic axis along z, the extraordinary-wave relation is

$$
\frac{\beta^2}{\varepsilon_\parallel}
+\frac{q_z^2}{\varepsilon_\perp}=k_0^2
\quad (\mu=1).
$$

Opposite signs of the two principal permittivities give a hyperbolic isofrequency surface. Rotating the optic axis changes how that surface intersects the propagation plane and can mix all six field components.

Positive-definite guided enumeration is one particular search contract, not the material model's full support. An indefinite layer can be handled by an explicit complex characteristic search even though it is ineligible for that enumeration. The hyperbolic tutorial uses this route and checks the result with an independently assembled Maxwell matching matrix.

The tensor kernels still require the longitudinal elimination, exterior sheets and selected directional subspaces to be numerically regular. A finite, physically meaningful tensor is not a promise that every coordinate chart is usable. The returned numerical evidence is part of interpreting the result.

Continue with [derivatives into observables](derivatives.md) or the [full-tensor worked calculation](../tutorials/full-tensor-observables.md).
