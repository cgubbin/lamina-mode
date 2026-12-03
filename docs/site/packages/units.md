# lamina-units: Units and spectral coordinates

Use typed lengths, wavelengths, frequencies, angular frequencies, vacuum wavenumbers and angles. Spectral transforms map caller coordinates to the canonical vacuum angular wavenumber, including transformation derivatives.

```rust
use lamina_units::Wavelength;
let wavelength = Wavelength::nanometres(1550.0_f64);
let k0 = wavelength.vacuum_wavenumber().vacuum_angular_wavenumber();
let expected = 2.0 * std::f64::consts::PI / 1.55e-4;
assert!((k0.as_inverse_centimetres() - expected).abs() < 1e-6);
```

This angular wavenumber is in rad/cm. A wavelength in metres must first be converted to centimetres in the explicit formula. Do not confuse cyclic wavenumber `1/lambda` with angular wavenumber `2*pi/lambda`. See [conventions](../conventions.md) for Python SI inputs.

[Complete Rust API (0.1.1)](https://docs.rs/lamina-units/0.1.1/lamina_units/) · [Source](https://github.com/cgubbin/lamina-units)

The [complete Rust consumer project](../examples/lamina-rust-examples.zip) includes this example as `units.rs`:

```sh
cargo run --locked --example units
```
