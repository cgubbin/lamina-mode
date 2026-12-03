# lamina-materials: Optical constitutive models

Evaluate optical permittivity/permeability with Drude, Lorentz, Drude–Lorentz, Sellmeier, Cauchy and tabulated models. Principal-axis and constant-tensor models represent anisotropy; orientations are applied by the core stack.

Analytic models support complex evaluation where their mathematical model is defined. Tabulated optical constants are real-axis data and do not imply a physical complex continuation. Named material records carry references and validity intervals; check those before extrapolation. The canonical spectral coordinate is vacuum angular wavenumber in inverse centimetres.

The [SiC tutorial](../tutorials/sic.md) demonstrates the corresponding Lorentz response through the Python interface. The Rust material API and Python constructors have different signatures; use the reference for your language.

[Complete Rust API (0.2.0)](https://docs.rs/lamina-materials/0.2.0/lamina_materials/) · [Source](https://github.com/cgubbin/lamina-materials)

## Use a named material in a stack

The [complete Rust consumer project](../examples/lamina-rust-examples.zip) includes `materials.rs`, which builds a 100 nm SiC film in air at 11.3 micrometres:

```sh
cargo run --locked --example materials
```

The named record supplies its literature identity and material model:

```rust
use lamina_materials::{database::silicon_carbide_wang_2012, MaterialRecord};
let record = silicon_carbide_wang_2012::<f64>();
println!("{}: {}", record.name(), record.source());
let film = record.model();
```

The source records a 10.3–12.6 micrometre interval; this is not a claim of global material-fit validity.
