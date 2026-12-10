# Tracking and characterising modes

A dispersion curve is only part of the story. At an avoided crossing, two branches can exchange most of their field localisation or polarisation character while their eigenvalues remain smooth. If we only sort the roots, it is easy to give the right number to the wrong physical interpretation.

Lamina provides several ways to follow modes. The right one depends on whether we are changing the structure or moving along a spectral branch.

## Changing a structure

`track_guided_modes` enumerates the guided basis at every geometry, then compares neighbouring bases by their power overlap. It can also use the local derivative to predict the next propagation constant:

$$
\beta(p+\Delta p)\simeq\beta(p)
+\frac{d\beta}{dp}\Delta p.
$$

The overlap supplies field information; the prediction helps resolve close matches. The API records a mode's birth, its index in each counted basis, and the station and cause of any loss. An identity is not quietly recycled onto another mode. For complete scalar families, a confident overlap that contradicts node order is reported as an ambiguity component. It is not replaced silently by an order-selected match. Refine the supplied geometry sequence to resolve the step; derivative predictions do not certify a large step by themselves. A mode leaving a restricted search window is unmatched, rather than evidence of physical cutoff.

This geometry-matching interface accepts scalar TE/TM bases and lossless coupled bases with open isotropic exteriors. Coupled matching uses full-vector fields and their signed unit-power normalisation. Hybrid spectral-order changes are treated conservatively as ambiguity, not resolved by index. Near a crossing, supply closer geometry stations. General lossy tracking and tensor exterior pairings are not supported. Thickness and real diagonal constitutive rates can supply coupled predictions; rotation and off-diagonal prediction directions remain unsupported. See the [tracking tutorial](../tutorials/mode-tracking.md) for a two-guide example.

## Following a dispersion branch

`GuidedBasis.continue_mode` starts from one accepted mode and follows its own branch to new wavelengths. It uses the neighbouring roots in the seed's complete basis to set a safe local search region. Crowded regions can be shrunk and steps subdivided. If the branch cannot be separated from its neighbour, continuation stops rather than jumping across it.

The returned `ModeContinuation` includes the values reached, search radii, shrink events and a stop kind/cause. Wavelengths must move monotonically away from the seed; the seed wavelength itself is not a new continuation station. Analytic materials are required for this route. Coupled-channel continuation also requires isotropic open exteriors.

Continuation follows the seeded branch. It does not discover a mode that enters elsewhere. `sweep_wavelength` combines the two jobs: enumerate the guided basis at every wavelength and maintain identity between those counted stations. For separable TE/TM families, node order and family labels establish identity. For hybrid modes it uses branch continuation and matches the result back to each counted basis.

The [hybrid continuation tutorial](../tutorials/hybrid-continuation.md) runs both operations on the same structure so the distinction is visible in the results.

## Know why a track ended

A missing value has several possible meanings:

| Evidence | Interpretation |
| --- | --- |
| `cutoff` in a complete counted basis | The guided mode is absent from the admissible window |
| `ambiguous` | Several matches are plausible; individual identity is not established |
| `unmatched` | No plausible overlap match was found |
| `unresolved` | Incomplete coverage prevents the absence claim |
| A continuation stop | The local branch-following conditions could not be maintained |

A `GuidedSweep.n_eff` array uses NaN where an identity has no value. Those entries are a convenience for plotting gaps; the track records carry the reason. They are not successful numerical results to feed to an objective.

Close or degenerate modes should be treated as a subspace. Individual labels and individual-mode derivatives may cease to be meaningful even when the subspace evolves smoothly. The basis records groups; supported local coupling/projection operations retain their own rank and gap conditions.

## Characterisation beyond effective index

The fields let us ask where the mode lives. Regional power fractions show how much longitudinal power is carried in each layer and exterior. Their derivatives show whether a perturbation moves the power from one part of the structure to another. These are often more informative design quantities than the effective index alone.

The group index connects spectral differentiation to transport:

$$
n_g=\frac{d\beta}{dk_0}
=n_{\rm eff}-\lambda_0\frac{dn_{\rm eff}}{d\lambda_0}.
$$

For a supported lossless dispersive mode, it can also be calculated from the energy velocity:

$$
v_g=\frac{P_x}{U},\qquad n_g=\frac{cU}{P_x},
$$

with the Brillouin energy per unit propagation length and invariant width

$$
U=\frac14\int\left[
\mathbf E^*\cdot\frac{\partial(\omega\varepsilon_0\boldsymbol\varepsilon)}{\partial\omega}\mathbf E
+\mathbf H^*\cdot\frac{\partial(\omega\mu_0\boldsymbol\mu)}{\partial\omega}\mathbf H
\right]dz.
$$

`group_index` compares the derivative and energy-velocity estimates and returns their discrepancy and conditioning. It raises a derivative failure if they do not agree within the requested tolerance. This is useful physical cross-checking, rather than just another way to print a slope.

For an isolated mode, `sensitivity` returns the beta rate and, on supported separable problems, the field and regional-power rates. It distinguishes observations attached to the material description from observations fixed in the laboratory. At a moving interface, even the meaning of a field derivative depends on which side and which observation is intended.

## Pairings, projection and coupling

A mode basis also supports questions about excitation and perturbation. Cross-structure overlap measures how a field in one structure aligns with modes in another. Projection gives expansion coefficients and a residual for a supplied field. Local perturbation matrices describe how a physical change couples retained modes, subject to the operation's material and spectral-gap restrictions.

These operations use the appropriate power or reciprocal pairing, explicit physical registration and the retained normalisation. They are not interchangeable Euclidean dot products of sampled arrays. In an open structure, the retained discrete modes do not automatically include the radiation continuum.

The [Python reference](../api-python.md) lists the current signatures. Start with an executed [tracking and characterisation calculation](../tutorials/mode-tracking.md) if you want to see the quantities together.

For a branch that turns back in frequency, use the [fold-aware continuation tutorial](../tutorials/stopped-light.md). It shows why holding frequency fixed becomes singular and how a coordinate-aware trace reaches the other side. [QNM tracking](qnms.md) provides a separate outgoing-pole workflow with explicit matching and coverage evidence.
