# Quasinormal modes and pole normalisation

An open resonator loses energy even without material absorption. Its natural field satisfies an outgoing condition, and its frequency is generally complex. These resonances are the quasinormal modes, or QNMs.

They connect a physical picture of the field to the poles of a Green function or scattering response. The normalisation is what makes that connection quantitative.

## Complex frequency and decay

With the convention $e^{-i\omega t}$, a passive pole has

$$
\omega_p=\omega_r-i\gamma,\qquad \gamma>0.
$$

The field amplitude decays as $e^{-\gamma t}$ and its energy as $e^{-2\gamma t}$. The pole quality factor and energy decay time are

$$
Q=\frac{\omega_r}{2\gamma},\qquad
\tau_E=\frac{1}{2\gamma}.
$$

A real-frequency transmission peak need not sit exactly at $\omega_r$, or have the width inferred from an isolated pole. Interference with other poles and a regular background can change the observed line shape.

At a complex outgoing frequency, the exterior field usually grows with distance on the real spatial axis. This is consistent with the outgoing analytic continuation. It is also why integrating its absolute-square field to infinity is not a sensible QNM normalisation.

## Specify the pole coordinate

A frequency pole at fixed beta and a propagation pole at fixed frequency are different residues. Lamina names the choice explicitly:

- `PoleVariable::K0AtFixedBeta`;
- `PoleVariable::BetaAtFixedK0`.

The residue changes under a spectral-coordinate conversion. Since $\omega=c k_0$,

$$
\operatorname*{Res}_{\omega=\omega_p}G
=c\,\operatorname*{Res}_{k_0=k_p}G,
$$

with c expressed in units consistent with the wavenumber. The derivative in the normalisation transforms inversely. A missing coordinate factor can leave a plausible field shape and a wrong residue.

## The scalar convention

For the primary field $\psi=E_y$ in TE or $\psi=H_y$ in TM, write

$$
L\psi=(p\psi')'+q\psi,\qquad
p=\frac1f,\quad q=k_0^2g-\frac{\beta^2}{f},
$$

where $(f,g)=(\mu,\varepsilon)$ for TE and $(\varepsilon,\mu)$ for TM. The scalar Green function uses $LG=\delta(z-z')$, with a positive unit flux jump.

For an explicit pole variable $\zeta$, the factor is

$$
N_\zeta=\int\left[-p_\zeta(\psi')^2+q_\zeta\psi^2\right]dz
+\psi_R^2(B_R)_\zeta-\psi_L^2(B_L)_\zeta,
$$

with outgoing boundary flux coefficients

$$
B_L=-\frac{i\kappa_L}{f_L},\qquad
B_R=+\frac{i\kappa_R}{f_R}.
$$

There is **no complex conjugation** in this product. Constitutive dispersion enters the derivatives of p and q. Outgoing-boundary dependence enters through B. The boundary terms represent the continued homogeneous exteriors; we do not numerically integrate an exponentially growing QNM to infinity.

The normalised field $\widehat\psi=\psi/\sqrt{N_\zeta}$ then gives

$$
\operatorname*{Res}_{\zeta=\zeta_p}G(z,z')
=\widehat\psi(z)\widehat\psi(z').
$$

Changing the unnormalised seed by a complex multiplier changes N by its square, leaving this residue invariant. The remaining common sign of the normalised field does not affect its product.

For coupled vector problems, the underlying statement uses left/right fields and the derivative of the operator. Do not assume the scalar formula or a conjugated energy integral applies unchanged to every tensor problem. The [mode guide](modes.md) gives the operator form and the selected API determines the supported normalisation.

## What the implementation retains

`ModePoint::normalize_with` returns a normalised mode with the accepted source point, chosen variable, finite-layer contributions, exterior segments, outgoing-boundary contributions, total factor, scale and conditioning. `fields(&sampling)` reconstructs its normalised field. A singular or poorly conditioned factor is an explicit failure, not a field with an arbitrary large scale.

Exterior bookkeeping must be consistent. In a special nondispersive normal-incidence case, a finite-layer Maxwell identity already contains the equivalent scalar boundary contribution. Adding that contribution again would double count it. The scalar convention above is explicit so that these equivalent expressions are not mixed by accident.

## From poles to a measured response

A scattering representation has the form

$$
S(\omega)=S_{\rm reg}(\omega)
+\sum_m\frac{R_m}{\omega-\omega_m}.
$$

The regular part can matter as much as the selected pole on a finite real-frequency window. Lamina provides pole selection/tracking, `scattering_residue`, QNM scattering-window reconstruction and supported design-rate operations. `QnmPoleSet` retains coverage evidence; `track_qnm_poles` retains matches, ambiguity and unmatched poles rather than treating a corrected root as a newly complete search.

Use a held-out direct response to check a reconstructed window. A small local residue error does not establish that the chosen pole set and regular part describe an entire spectrum.

The [worked QNM tutorial](../tutorials/qnm-normalisation.md) checks normalised fields against an independent Green-function contour and shows negative controls. The same tutorial links a Bragg-defect example in which a tracked pole becomes a practical design coordinate.
