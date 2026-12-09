# lamina-py

Python modal analysis for planar electromagnetic structures.

[Documentation](https://cgubbin.github.io/lamina-mode/) · [Examples](https://cgubbin.github.io/lamina-mode/showcase/) · [API](https://cgubbin.github.io/lamina-mode/api/)

## Your first guided mode

Install the Python package in a virtual environment. NumPy is used for returned arrays; Matplotlib is only needed for plotting.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install lamina-py==0.5.0
```

The package is installed as `lamina-py` and imported as `lamina`. On a platform with a compatible wheel, installation needs no Rust compiler.

A symmetric dielectric slab with refractive index 2, thickness 300 nm and air surroundings supports a fundamental TE mode at a vacuum wavelength of 1550 nm:

```python
import lamina

stack = lamina.Stack(
    left=1.0,
    layers=[lamina.Layer.from_index(2.0, 300e-9)],
    right=1.0,
)
request = lamina.GuidedRequest(wavelength_m=1.55e-6, family="TE")
basis = lamina.enumerate_guided_modes(stack, request, strict=True)
print(f"Effective index: {basis.n_eff[0].real:.8f}")
slope = basis.n_eff_sensitivity(0, lamina.Parameter.thickness(0))
print(f"Thickness sensitivity: {slope.real * 1e-9:.8f} per nm")
```

Expected output:

```text
Effective index: 1.55875019
Thickness sensitivity: 0.00141365 per nm
```

Lengths are metres. Effective index is dimensionless; the returned thickness derivative is per metre. `Layer.from_index` takes a refractive index; a bare scalar material such as `left=1.0` is relative permittivity with relative permeability 1.

`strict=True` requires the guided enumeration to satisfy its coverage checks. It does not certify a complete radiation basis. Guided enumeration is for supported lossless guided problems. Use the [complex modal route](https://cgubbin.github.io/lamina-mode/tutorials/sic/) for the lossy surface-wave example.

Continue to [fields and an independent dispersion check](https://cgubbin.github.io/lamina-mode/tutorials/slab/).


### Constitutive value snapshots

`epsilon, mu, isotropic = stack.constitutive_tensors(wavelength_m)` evaluates the
existing material models and rotations at a physical wavelength in metres.
Epsilon/mu are relative, lab-frame complex128 arrays with shape `(regions,3,3)`;
structural-isotropy flags are bool with shape `(regions,)`. Region order is left
exterior, finite layers, right exterior. The arrays are immutable value snapshots,
not derivative objects; geometry and terminations remain properties of `Stack`.
Equal tensor entries do not change a structurally tensor material into a scalar
region. Tabulated models retain their existing supported-domain restrictions.

## Weakly leaky SOI fields

Use `modal_basis(..., finite_distance_fields=True)` to retain the substrate in
supported lossless isotropic stacks. Inspect `basis.modes[i].field_qualification`
or `basis.profile(i, z_m).field_qualification`: finite-distance fields do not
certify leakage accuracy. Strict recovery remains the default.

Run `python examples/weakly_leaky_soi.py` from this directory for a standalone
220 nm silicon / 1.49 micrometre BOX / silicon-substrate example. The complete
mathematical and support contract is in `../docs/finite-distance-fields.md`.

## Floating-point controls

Python operations preserve the caller's floating-point controls and run Lamina calculations with subnormal arithmetic enabled. This also applies to field callbacks and calls from external Python worker threads. The controls are restored on success and error; the package does not change a process-wide numerical policy. See the [floating-point environment contract](../docs/floating-point-environment.md) for Rust and foreign-call boundaries.
