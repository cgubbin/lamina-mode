# API reference

## Python: `lamina-py` 0.3.0

The import name is `lamina`. Start with these public interfaces:

| Task | API | Inputs and result |
| --- | --- | --- |
| Define a planar structure | `Stack`, `Layer.from_index` | Ordered finite layers between left and right materials |
| Define material response | `Material`, `Lorentz`, `DrudeLorentz`, `SellmeierMaterial`, `Tabulated` | Relative constitutive response and its spectral dependence |
| Enumerate guided modes | `GuidedRequest`, `enumerate_guided_modes` | Vacuum wavelength in metres, family, coverage-controlled guided basis |
| Reconstruct fields | `GuidedBasis.field_arrays`, `ModalBasis.field_arrays` | Positions in metres; complex E/H component arrays |
| Differentiate effective index | `GuidedBasis.n_eff_sensitivity`, `Parameter.thickness` | Mode index and physical perturbation; complex scalar derivative |
| Search a complex chart | `chart_window_covering`, `modal_basis` | Wavelength, beta rectangle and exterior-sheet choices |

See the [Python signatures and usage reference](api-python.md). For additional signatures, arguments, returned records and exceptions, see the [versioned Python API source and docstrings](https://github.com/cgubbin/lamina-mode/blob/v0.3.0/lamina-py/python/lamina/__init__.py) and [native type signatures](https://github.com/cgubbin/lamina-mode/blob/v0.3.0/lamina-py/python/lamina/_native.pyi). Python's `help(lamina.GuidedRequest)` and `help(lamina.GuidedBasis.field_arrays)` show the installed version's reference directly.

## Rust

Rustdoc provides complete type and method references:

- [lamina-core 0.2.2](https://docs.rs/lamina-core/0.2.2/lamina_core/): planar stacks, coordinates, scattering/transfer response and physical derivatives.
- [lamina-mode 0.3.0](https://docs.rs/lamina-mode/0.3.0/lamina_mode/): spectral discovery, modal representation, fields and sensitivities.
- [lamina-design 0.1.0](https://docs.rs/lamina-design/0.1.0/lamina_design/): independent variables, parameterisation, quantities and engineering objectives.

The Python modal package does not expose every Rust solver or the Rust design layer. Each tutorial identifies its language explicitly.
