# The modal problem

A spectrum is the response to an incident field. A mode is a field that satisfies Maxwell's equations and the boundary conditions without that incident field. It is often the more useful object: once we know a mode, we can ask where its energy is, how it propagates, and how a small change to the structure moves it.

Lamina keeps the physical problem, the numerical search and the resulting modal representation separate. That matters most when a calculation is difficult. Finding a root, recovering a well-conditioned field and constructing a useful basis are related tasks, but success at one does not settle the others.

## Geometry and Maxwell's equations

The layers are normal to $z$. We take propagation along $x$, with no variation along $y$, and write

$$
\mathbf E(x,z,t)=\mathbf e(z)e^{i\beta x-i\omega t},\qquad
\mathbf H(x,z,t)=\mathbf h(z)e^{i\beta x-i\omega t}.
$$

With this convention,

$$
\nabla\times\mathbf E=i\omega\mu_0\boldsymbol\mu\mathbf H,
\qquad
\nabla\times\mathbf H=-i\omega\varepsilon_0\boldsymbol\varepsilon\mathbf E.
$$

The relative constitutive tensors may depend on frequency. An orientation $R$ maps a tensor from its material frame into the stack frame:

$$
\boldsymbol\varepsilon_{\rm stack}
=R\boldsymbol\varepsilon_{\rm material}R^{\mathsf T}.
$$

In an isotropic layer, the normal wavevector satisfies

$$
q^2=\varepsilon\mu k_0^2-\beta^2,
\qquad k_0=\frac{\omega}{c}=\frac{2\pi}{\lambda_0}.
$$

TE has $(E_y,H_x,H_z)$; TM has $(H_y,E_x,E_z)$. Some anisotropic orientations preserve this separation. General rotations couple the two families, giving hybrid modes with all six components. The coupled formulations propagate the tangential state

$$
\boldsymbol\psi=(E_x,\ Z_0H_y,\ E_y,\ -Z_0H_x)^{\mathsf T}.
$$

The [anisotropy tutorial](../tutorials/anisotropy.md) shows the transition from separable to hybrid fields. There is no scalar effective-index replacement for the rotated tensor in that calculation.

## Decide which spectral problem you mean

A useful first question is what remains fixed.

| Problem | Held fixed | Solved for |
| --- | --- | --- |
| Guided propagation | Real vacuum wavelength | Real $\beta$ |
| General discrete propagation modes | Wavelength, boundaries and exterior sheets | Complex $\beta$ |
| Cavity or radiation poles | In-plane $\beta$ and radiation convention | Complex $k_0$ or frequency |

The effective index is

$$
n_{\rm eff}=\frac{\beta}{k_0}.
$$

At real frequency, positive $\operatorname{Im}\beta$ gives decay along propagation. At real $\beta$, an outgoing pole with negative $\operatorname{Im}\omega$ decays in time. These are different spectral problems, with different derivatives and pole normalisations.

Python's `enumerate_guided_modes` and `modal_basis` work at a stated vacuum wavelength. Rust also provides `FrequencyProblem`, search plans and owned `ModePoint` results for complex-frequency problems. Python lengths use metres and beta uses rad/m; the Rust interfaces use their documented typed quantities and canonical inverse-centimetre coordinates.

## Boundary conditions are part of the mode

A bound guided mode decays into its open exteriors. A leaky mode satisfies an outgoing radiation condition continued onto a specified sheet. A PEC wall sets tangential electric field to zero; a PMC wall sets tangential magnetic field to zero. A PML gives an artificial finite representation of an exterior.

Choosing the other square root of $q$ can therefore change the physical problem. `ChartWindow` records the exterior-sheet choices for open complex-beta searches. `BetaWindow` describes the complex-beta rectangle for a structure closed on both sides. The [film](../tutorials/film-polaritons.md) and [cavity](../tutorials/cavity-polaritons.md) examples use these two routes respectively.

## Count, then refine

For a modal characteristic $F(\zeta)$, a mode satisfies

$$
F(\zeta)=0.
$$

A local root solver can refine a promising guess. It cannot tell us whether another root was missed. On a suitable contour $\Gamma$, the argument principle supplies the extra information:

$$
N-P=\frac{1}{2\pi i}\oint_\Gamma
\frac{F'(\zeta)}{F(\zeta)}\,d\zeta.
$$

Here zeros and poles are counted with multiplicity. The characteristic and its chosen sheet must be regular on the contour; identifying the result with a zero count needs a pole-free interior. Lamina retains the search evidence and any unresolved regions rather than presenting every run as a complete set.

Eligible separable, lossless guided problems also admit an oscillation count. Full-tensor guided searches use the coupled characteristic and contour evidence. After discovery, roots are corrected and checked against the physical conditions.

In Python, read `expected`, `found`, `completeness` and `unresolved` on a guided basis. `strict=True` asks for complete guided coverage of that request. A general modal basis carries `status`, `scope`, `expected`, `found` and `unresolved`. A small characteristic value on its own answers much less than these records do.

## Fields and normalisation

At a root, the homogeneous field is determined only up to a nonzero complex multiplier. We need a normalisation before comparing power or expanding another field in the modes.

For a forward lossless guided mode, the longitudinal power per metre of invariant width is

$$
P_x=\frac12\operatorname{Re}\int
(\mathbf E\times\mathbf H^*)\cdot\hat{\mathbf x}\,dz.
$$

Guided fields have unit signed power, $|P_x|=1\ {\rm W/m}$, with an explicit phase convention. Python returns E in V/m and H in A/m. `field_arrays(z_m)` returns arrays shaped `(modes, positions, 3)`; the one-sided `side` argument chooses the value at an interface.

Without surface currents, the useful interface checks are tangential E/H and normal D/B. Normal E itself can jump. Plots are usually rescaled for readability, so distinguish the plotted relative amplitude from the returned unit-power field.

General discrete beta bases use an unconjugated reciprocal pairing, with conditioning and phase evidence. A pole needs another normalisation again. For a simple spectral pole, the residue has the schematic form

$$
\operatorname*{Res}_{\zeta=\zeta_*}L(\zeta)^{-1}
=\frac{\mathbf u\mathbf v^{\mathsf T}}
{\mathbf v^{\mathsf T}L_\zeta(\zeta_*)\mathbf u},
\qquad
L\mathbf u=0,\quad\mathbf v^{\mathsf T}L=0.
$$

The left/reciprocal partner is not universally the complex conjugate of the right mode. The operator derivative includes constitutive dispersion and any spectral dependence of the boundary conditions. An ordinary conjugated energy integral is not a general substitute.

Rust's `ModePoint::normalize_with` makes the pole coordinate explicit through `K0AtFixedBeta` or `BetaAtFixedK0`. These are planar Fourier-component residues, not finite three-dimensional mode volumes.

## Derivatives of a mode

For an isolated simple root,

$$
\frac{d\beta}{dp}=-\frac{F_p}{F_\beta}.
$$

The parameter might be a layer thickness, a material response or an orientation. The field derivative follows by differentiating the homogeneous problem and its normalisation:

$$
L\,\mathbf u_p
=-\left(L_p+L_\beta\frac{d\beta}{dp}\right)\mathbf u.
$$

Power and phase conditions fix the otherwise arbitrary derivative along $\mathbf u$. This is why differentiating a normalised field means more than differentiating its propagation constant.

`n_eff_sensitivity` gives the effective-index rate. For a supported separable guided problem, `sensitivity` also gives normalised field rates and regional power rates. A tensor/rotation perturbation or coupled-channel mode may provide beta rates without those extra quantities; use the contract for the particular operation.

The [tracking and characterisation tutorial](../tutorials/mode-tracking.md) checks beta, field and power derivatives against independently solved neighbouring structures.

## From individual modes to a basis

Pairings and projection let us use the modes as a representation. The guided power overlap is

$$
C_{ab}=\frac14\int
\left(\mathbf E_a\times\mathbf H_b^*
+\mathbf E_b^*\times\mathbf H_a\right)
\cdot\hat{\mathbf x}\,dz.
$$

It has the same units as power and gives one W/m for the self-overlap of a forward unit-power mode. Cross-structure overlaps need a shared physical coordinate frame. `power_overlap` accepts explicit origins; matching array indices is not a substitute for aligning interfaces.

Python exposes guided overlap, reciprocity, regional quadratic integrals, field projection and supported local perturbation/coupling operations. General modal bases have corresponding reciprocal pairings and projection contracts, including absent entries when an open-tail integral diverges. A Gram solve and its conditioning matter when the retained modes are not orthogonal in the chosen pairing.

A complete discrete count in a finite search region is not a complete electromagnetic field space. Basis adequacy, radiation-continuum representation, truncation and PML/boundary convergence still need to be tested for the quantity being calculated.

For the next step, read [tracking and characterisation](tracking.md), or work through the [tutorial](../tutorials/mode-tracking.md).

For indefinite tensors and the available planar formulations, see [full anisotropy](full-anisotropy.md). For open resonances, see [QNMs and normalisation](qnms.md); for the continuation from physical parameters to measured quantities, see [derivatives into observables](derivatives.md).
