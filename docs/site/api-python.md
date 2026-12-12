# Python API signatures and usage

Reference for `lamina-py` 0.3.0. Inputs, returned data and restrictions below follow the installed public API. See the tutorials for complete runnable workflows.

## Stack

```python
Stack(left: 'AnyMaterial', layers: 'tuple[Layer, ...]', right: 'AnyMaterial', left_termination: 'Wall | Pml | None' = None, right_termination: 'Wall | Pml | None' = None) -> None
```

A planar multilayer: left exterior, finite layers along +z, right exterior.

Materials may be given as a scalar model (`Material`, `SellmeierMaterial`, `Lorentz`,
`DrudeLorentz`, `Tabulated`), a tensor material (`Diagonal`, `Biaxial`, `Uniaxial(...)`,
`TensorMaterial`), or a relative permittivity.
Layers may be given as a `Layer` or as a `(material, thickness_m)` pair. Each side is
open (None) or closed by a `Wall` or a `Pml` on or outside its outermost interface.

## Layer

```python
Layer(material: 'AnyMaterial', thickness_m: 'float') -> None
```

A finite layer of the stack.

### Layer.from_index

```python
from_index(n: 'float', thickness_m: 'float') -> 'Layer'
```

A nonmagnetic layer of real refractive index `n` (ε = n²). A bare
number given as a layer material is a permittivity, not an index.

## Material

```python
Material(relative_permittivity: 'float', relative_permeability: 'float' = 1.0) -> None
```

A constant, real, positive relative permittivity and permeability.

### Material.from_index

```python
from_index(n: 'float') -> 'Material'
```

A nonmagnetic material of real refractive index `n`: ε = n².

A bare number given as a material is a relative permittivity, not an
index: `Stack(left=1.444**2, ...)` or `Material.from_index(1.444)`.

## Lorentz

```python
Lorentz(epsilon_infinity: 'float', oscillators: 'tuple[tuple[float, float, float], ...]') -> None
```

A Lorentz dielectric: ε(k0) = ε∞ + Σ Δεⱼ Ωⱼ² / (Ωⱼ² − k0² − i Γⱼ k0), μ = 1.

`oscillators` holds `(Δεⱼ, Ωⱼ, Γⱼ)` with the resonance Ωⱼ and damping Γⱼ as
angular wavenumbers k0 = ω/c in rad/m. An undamped resonance may not sit at
the operating wavelength. A damped model is lossy: guided enumeration
refuses it.

## DrudeLorentz

```python
DrudeLorentz(epsilon_infinity: 'float', plasma_rad_per_m: 'float', damping_rad_per_m: 'float', oscillators: 'tuple[tuple[float, float, float], ...]' = ()) -> None
```

A Drude–Lorentz conductor: ε(k0) = ε∞ − Ωp² / (k0² + i Γ k0) + Σ Δεⱼ Ωⱼ² /
(Ωⱼ² − k0² − i Γⱼ k0), μ = 1, with the plasma Ωp and every damping and
resonance as angular wavenumbers in rad/m.

## SellmeierMaterial

```python
SellmeierMaterial(constant: 'float', terms: 'tuple[tuple[float, float], ...]') -> None
```

A dispersive dielectric: ε(λ) = constant + Σ Bⱼ λ² / (λ² − λⱼ²), μ = 1.

`terms` holds `(Bⱼ, λⱼ in metres)` pairs. No pole may sit at the operating
wavelength.

## Tabulated

```python
Tabulated(wavelength_m: 'tuple[float, ...]', relative_permittivity: 'tuple[complex, ...]', relative_permeability: 'float' = 1.0) -> None
```

A complex relative permittivity tabulated at ascending wavelengths (m),
interpolated linearly in k0 and held constant at its value at the operating
wavelength, which must lie inside the table. It has no wavelength
dispersion, so a wavelength sensitivity or a group index is `InvalidInput`.

## GuidedRequest

```python
GuidedRequest(wavelength_m: 'float', family: "Literal['TE', 'TM', 'all']" = 'all', direction: "Literal['forward', 'backward']" = 'forward', abs_beta_rad_per_m: 'tuple[float, float] | None' = None, cutoff_margin_rad_per_m: 'float | None' = None, phase_tolerance: 'float' = 1e-10, max_subdivisions: 'int' = 1000, refinement: 'Refinement' = <factory>) -> None
```

What to enumerate: one wavelength, family and direction.

`family` is "TE" or "TM" for one polarisation of a separable stack, or
"all" (the default) for every mode, counted on the coupled TE/TM channel
and labelled TE, TM or hybrid.

`abs_beta_rad_per_m` is the open interval of |beta| to search. When it is
None, `enumerate_guided_modes` searches from 0 to just above the highest
material light line and records the resolved window in the result's input.
`phase_tolerance` is in cycles of pi, as in lamina-mode. When
`cutoff_margin_rad_per_m` is None it resolves to 1e-5 rad/m for TE and TM
and to 1e-6 k0 for every mode, whose count by the argument principle needs
clearance from the branch point at the light line.

## GuidedBasis

```python
GuidedBasis(conventions: 'Mapping[str, str]', assumption: 'str', input: 'GuidedInput', input_hash: 'str', k0_rad_per_m: 'float', light_line_rad_per_m: 'float', upper_bound_rad_per_m: 'float', eligible_rad_per_m: 'tuple[float, float] | None', expected: 'int | None', found: 'int', completeness: "Literal['complete', 'partial', 'count_unknown']", count_method: "Literal['oscillation', 'argument_principle']", count_evidence: 'CountEvidence | None', degeneracy_gap_rad_per_m: 'float', regions: 'tuple[SolvedRegion, ...]', modes: 'tuple[Mode, ...]', unresolved: 'tuple[Gap, ...]') -> None
```

The guided modes of one stack in one window, with their evidence.

`completeness` is "complete" when every counted state in the eligible
window has one accepted root, "partial" when some are unresolved, and
"count_unknown" when the count failed. `count_method` is "oscillation"
for TE or TM of a stack of isotropic and diagonal regions and
"argument_principle" otherwise, with its `count_evidence`. Modes whose |β|
lie within `degeneracy_gap_rad_per_m` of a neighbour share a
`degenerate_group`. `regions` holds each region as solved (left exterior,
layers, right exterior).

### GuidedBasis.field_arrays

```python
field_arrays(self, z_m: 'Sequence[float] | np.ndarray', modes: 'Sequence[int] | None' = None, side: 'str' = '+z') -> 'tuple[np.ndarray, np.ndarray]'
```

Unit-power E (V/m) and H (A/m) of `modes` (default: all) at positions
z (m), as complex128 arrays of shape (n_modes, n_points, 3), identical to
`sample_fields` mode by mode.

`side` picks the one-sided limit of a sample exactly on an interface:
"+z" (default) the region above it, "-z" the region below. Positions
are compared with the interfaces in metres, so a position one ulp
away from an interface is not on it.

### GuidedBasis.n_eff_sensitivity

```python
n_eff_sensitivity(self, mode_index: 'int', parameter: 'Parameter') -> 'complex'
```

dn_eff/dp of one mode per the parameter's SI unit, from dβ/dp.

At fixed wavelength dn_eff/dp = (dβ/dp)/k0. For `Parameter.wavelength()`,
n_eff = βλ/(2π) also varies through k0: dn_eff/dλ = (dβ/dλ)/k0 + n_eff/λ.

### GuidedBasis.power_fractions

```python
power_fractions(self, mode_index: 'int') -> 'np.ndarray'
```

The fraction of one mode's power in each region (left exterior, layers,
right exterior), from closed-form flux integrals; the fractions sum to
one. Unlike `sensitivity(...).power_fractions`, this needs no parameter
and holds for modes solved on the coupled channel.

## Parameter

```python
Parameter(kind: 'str', layer: 'int | None' = None, interface: 'int | None' = None, region: 'int | None' = None, term: 'int | None' = None, component: 'tuple[int, int] | None' = None, axis: 'str | None' = None) -> None
```

A stack or material parameter to differentiate with respect to.

Regions run left exterior (0), layers (1..n), right exterior (n + 1).
Interfaces run 0..n from the left. Build one with the class methods.
Parameters whose stack-frame rate is off-diagonal or complex (tensor
components off the diagonal, rotations), and every parameter of a mode
counted by the argument principle, give dβ only: request no `z_m`.

## Refinement

```python
Refinement(residual_atol: 'float' = 0.0, residual_rtol: 'float' = 1e-09, native_atol: 'float' = 1e-10, native_rtol: 'float' = 1e-10, max_updates: 'int' = 32, max_backtracks: 'int' = 12, max_evaluations: 'int' = 256) -> None
```

Root-correction controls.

A root is accepted when its Newton correction in lamina-mode's native
coordinate is within `native_atol + native_rtol * |z|` and its residual is
within `residual_atol + residual_rtol * k0`. The characteristic is linear
in wavenumber, so the k0-relative limit means the same at every device
scale. The native tolerances and budgets default to lamina-mode's.

## enumerate_guided_modes

```python
enumerate_guided_modes(stack: 'Stack', request: 'GuidedRequest', strict: 'bool' = False) -> 'GuidedBasis'
```

Enumerate the guided modes of `stack` for `request`.

Partial coverage is a result, not an error: read `completeness`,
`expected`, `found` and `unresolved` together. With `strict`, a result that
is not certified complete raises `EnumerationIncomplete` (carrying its
gaps) instead. Invalid inputs raise `InvalidInput`, and a stack closed by a
`Pml` raises its subclass `UnsupportedTermination`; a failed enumeration
raises `EnumerationFailed`.

## chart_window_covering

```python
chart_window_covering(stack: 'Stack', wavelength_m: 'float', beta_rect_rad_per_m: 'tuple[tuple[float, float], tuple[float, float]]', sheets: "tuple[Literal['proper', 'improper'] | None, Literal['proper', 'improper'] | None]") -> 'tuple[ChartWindow, float]'
```

The smallest chart window whose image covers the β rectangle
`((re_low, re_high), (im_low, im_high))` (rad/m) on `sheets`, one per side
(left, right), None for a closed side, and the extra area of its β image
(rad²/m²). A rectangle meeting a stated sheet's cut, where a leaky mode
would be reached across a branch cut, raises `InvalidInput` naming the
side. The basis of the window holds every mode in it, each with its sheet.

## modal_basis

```python
modal_basis(stack: 'Stack', wavelength_m: 'float', family: "Literal['TE', 'TM']", window: 'BetaWindow | ChartWindow', *, degeneracy_gap_rad_per_m: 'float | None' = None, self_pairing_rtol: 'float' = 1e-08) -> 'ModalBasis'
```

Every mode of `stack` in `window`: a `BetaWindow` for a stack closed by
walls or PMLs on both sides, a `ChartWindow` for one with an open side.

An incomplete basis is a result, not an error: read `status`, `expected`,
`found` and `unresolved` together; a cell whose PML scale leaves the
representable range is unresolved with cause "scale". Invalid inputs,
including a `BetaWindow` on a stack with an open side, a `ChartWindow`
taller than one period, and a window on which a PML's scale leaves the
representable range (naming the side and the log-magnitude), raise
`InvalidInput`; a self-pairing quadrature over its budget or a singular
open tail raises `IntegrationFailed` and field recovery `FieldsFailed`.

## ModalBasis

```python
ModalBasis(conventions: 'Mapping[str, str]', definitions: 'Mapping[str, str]', assumption: 'str', input: 'ModalBasisInput', input_hash: 'str', k0_rad_per_m: 'float', chart: 'str', window_beta_image_rad_per_m: '_Rect', scope: 'str', status: "Literal['complete', 'incomplete', 'count_failed']", expected: 'int | None', found: 'int', unresolved: 'tuple[UnresolvedRegion, ...]', groups: 'tuple[tuple[int, ...], ...]', modes: 'tuple[BasisMode, ...]') -> None
```

Every mode of a stack in a window, with its evidence: a β window for a
stack closed by walls or PMLs ("wavenumber" chart, scope "discrete"), a
chart window for one with an open side ("one_exterior" or
"two_exterior" chart, scope "discrete_without_continuum": the guided and
leaky modes in the window, never the radiation continuum, so they do not
span the stack's fields).

`expected` is the count from the argument principle over the window
boundary and `found` the distinct accepted modes. `status` is "complete"
when they agree, nothing is unresolved and every mode is normalised;
"count_failed" when the boundary count failed; else "incomplete". Modes
are in the order of `definitions["ordering"]`; `groups` lists the
near-degenerate groups, whose members form an unconjugated Löwdin basis.

### ModalBasis.field_arrays

```python
field_arrays(self, z_m: 'Sequence[float] | np.ndarray', modes: 'Sequence[int] | None' = None, side: 'str' = '+z') -> 'tuple[np.ndarray, np.ndarray]'
```

Normalised E (V/m) and H (A/m) of `modes` (default: all) at positions
z (m), as complex128 arrays of shape (n_modes, n_points, 3), identical to
`profile` mode by mode, with the interpreter lock released.

`side` picks the one-sided limit of a sample exactly on an interface:
"+z" (default) the region above it, "-z" the region below. Positions
are compared with the interfaces in metres, so a position one ulp
away from an interface is not on it.

# Tensors, boundaries, overlaps and tracking

## Rotation

```python
Rotation(matrix: '_Matrix') -> None
```

A proper rotation R from a material's own frame (axes a, b, c) to the
stack frame (x, y, z): column k holds the stack-frame components of
material axis k, and T_stack = R T Rᵀ. Only the matrix is recorded; the
constructors resolve angles to it, with exact entries at quarter turns.
A matrix that is not orthonormal with determinant +1 (to 1e-12) is
`InvalidInput` when a stack using it is resolved.

## Uniaxial

```python
Uniaxial(ordinary: 'ScalarModel | float', extraordinary: 'ScalarModel | float', rotation: 'Rotation | Any | None' = None, *, optic_axis: 'tuple[float, float] | None' = None) -> 'Biaxial'
```

A uniaxial medium: the ordinary model on axes a and b, the
extraordinary model on the optic axis c, oriented by `rotation` or by
`optic_axis=(θ, φ)` (see `Rotation.from_optic_axis`).

## Biaxial

```python
Biaxial(a: 'ScalarModel', b: 'ScalarModel', c: 'ScalarModel', rotation: 'Rotation' = <factory>) -> None
```

A medium with one scalar model on each principal axis a, b, c, oriented
in the stack frame by `rotation` (identity by default). The region's class,
diagonal or full, and its separability follow from the rotation's exact
entries.

## Diagonal

```python
Diagonal(x: 'ScalarModel', y: 'ScalarModel', z: 'ScalarModel') -> None
```

A medium with one scalar model on each stack axis x, y and z: ε and μ
diagonal in the stack frame.

## TensorMaterial

```python
TensorMaterial(relative_permittivity: 'Any', relative_permeability: 'Any' = (((1+0j), 0j, 0j), (0j, (1+0j), 0j), (0j, 0j, (1+0j))), rotation: 'Rotation' = <factory>) -> None
```

Constant complex relative permittivity and permeability tensors in the
material's own frame, oriented in the stack frame by `rotation`. The class
is full whatever the entries.

## Wall

```python
Wall(kind: "Literal['pec', 'pmc']", z_m: 'float') -> None
```

A perfect electric (`"pec"`) or perfect magnetic (`"pmc"`) wall at absolute
`z_m` in the stack frame (z = 0 at the first interface).

A PEC wall makes the tangential electric field vanish, a PMC wall the tangential
magnetic field. The exterior material fills the gap between the wall and the stack.

## Pml

```python
Pml(start_z_m: 'float', thickness_m: 'float', order: 'float', strength: 'complex', backing: "Literal['pec', 'pmc']") -> None
```

A perfectly matched layer of the exterior material, backed by a `"pec"` or
`"pmc"` wall.

It starts at absolute `start_z_m` in the stack frame and extends outward, away from
the layers, by `thickness_m`. With ζ the outward distance into it, the complex
stretch is s(ζ) = 1 + strength (ζ/thickness)^order, with order ≥ 0, Re strength ≥ 0
and Im strength > 0. Every field is required.

## BetaWindow

```python
BetaWindow(re_rad_per_m: 'tuple[float, float]', im_rad_per_m: 'tuple[float, float]') -> None
```

A rectangle of the complex β plane in rad/m, for stacks closed on both
sides: Re β in `re_rad_per_m`, Im β in `im_rad_per_m`, each ascending.

## ChartWindow

```python
ChartWindow(re: 'tuple[float, float]', im: 'tuple[float, float]') -> None
```

A rectangle in the dimensionless conformal coordinate z, for stacks
with an open side: Re z in `re`, Im z in `im`, each ascending, less than
one period, 2π, tall. With one open side β² = k0² (χ + e^{2z}) and
κ = i k0 e^z; with two, β² = k0² (s + e^{2z} + r² e^{−2z}),
κ_L,R = i k0 (e^z ∓ r e^{−z}), r = (χ_L − χ_R)/4, s = (χ_L + χ_R)/2.
`chart_window_covering` builds one from a β rectangle on stated sheets.

## power_overlap

```python
power_overlap(first: 'GuidedBasis', first_mode: 'int', second: 'GuidedBasis', second_mode: 'int', origins_m: 'tuple[float, float]' = (0.0, 0.0)) -> 'PowerOverlap'
```

The power overlap of mode `first_mode` of `first` with mode `second_mode`
of `second`, linear in the first, in W/m.

The two bases may come from different stacks at one wavelength.
`origins_m` places each basis's first interface in a common frame; the
default aligns them. A different wavelength, a non-finite origin or a mode
index out of range raises `InvalidInput`; field recovery raises
`FieldsFailed`, and a quadrature over its budget `IntegrationFailed`.

## reciprocity

```python
reciprocity(first: 'GuidedBasis', first_mode: 'int', second: 'GuidedBasis', second_mode: 'int', origins_m: 'tuple[float, float]' = (0.0, 0.0)) -> 'Reciprocity'
```

The unconjugated, antisymmetric flux ∫ (E1 × H2 − E2 × H1) · x dz of two
unit-power modes, in W/m, registered and checked as for `power_overlap`.

## basis_pairing

```python
basis_pairing(first: 'ModalBasis', second: 'ModalBasis', origins_m: 'tuple[float, float]' = (0.0, 0.0)) -> 'BasisPairing'
```

Both pairing matrices between two modal bases at one wavelength.

`origins_m` places each stack's first interface in a common frame; the
walls must then coincide in kind and position, and PMLs in start,
thickness, profile and backing, and an open side must be open in both
(materials may differ). Beyond the stacks an open side contributes a
closed-form tail: unconjugated by analytic continuation for guided and
leaky modes alike; a conjugated entry whose tail diverges is nan with
cause "unbounded" in `conjugated_absent`.
Otherwise, or at different wavelengths, `InvalidInput`; a quadrature over
its budget raises `IntegrationFailed` and field recovery `FieldsFailed`.

## track_guided_modes

```python
track_guided_modes(stacks: 'Sequence[Stack]', request: 'GuidedRequest', parameter: 'Parameter | None' = None, values: 'Sequence[float] | None' = None, minimum_overlap_w_per_m: 'float' = 0.2, ambiguity_margin: 'float' = 0.01) -> 'GuidedSweep'
```

Follow the guided modes of a sequence of stacks at one wavelength.

Each stack is enumerated (a counted basis at every step). Consecutive bases
are matched by power overlap: a pair is plausible above
`minimum_overlap_w_per_m` (unit-power modes overlap themselves at 1 W/m) and
within `ambiguity_margin` of the best score on both sides. When `parameter`
is given with its `values` (one per stack, SI), each mode's β predicted along
it breaks overlap ties. Modes appearing later are followed from the step
where they appear. TE or TM bases only; modes of the coupled channel raise
`InvalidInput`.

## sweep_wavelength

```python
sweep_wavelength(stack: 'Stack', request: 'GuidedRequest', wavelengths_m: 'Sequence[float]') -> 'GuidedSweep'
```

Enumerate the guided modes of `stack` at each wavelength and follow them.

Identity is the label and order within a family: TE or TM modes of a
separable stack are ordered by node count and cannot cross one another,
and a TE/TM crossing is separated by label. When the bases hold hybrid
modes (which can approach and anticross), identity is each mode's own
dispersion branch (`continue_mode`), matched at every step to the counted
basis; the wavelengths must then be monotone and the open exteriors
isotropic. A mode lost to
cutoff is certified absent; one lost in an incomplete basis is
"unresolved". Modes appearing later are followed from where they appear.

## Propagation-constant accuracy

`basis.beta_accuracy(mode_index, relative_tolerance=0.01, absolute_tolerance_rad_per_m=0.0)` returns an owned `BetaAccuracy` assessment. Both guided and windowed modal bases expose this method. Use `quality.imaginary.require_value()` for guarded component access; unresolved or unavailable accuracy raises `AccuracyUnavailable`. See [mode accuracy](guides/mode-accuracy.md) for units, evidence and limitations.

`basis.refine_beta(mode_index, relative_tolerance=0.01,
absolute_tolerance_rad_per_m=0.0, matching_z_m=None, max_updates=16)` performs
explicit physical-coordinate finishing and returns an owned `BetaRefinement`.
Its `beta_rad_per_m`, `n_eff`, `original_beta_rad_per_m`, component assessments
and two matching-run records remain separate from the unchanged source basis.
See [mode accuracy](guides/mode-accuracy.md) for the support envelope and examples.
