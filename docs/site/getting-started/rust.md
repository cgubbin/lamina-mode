# Your first multilayer response

Use Rust 1.94 or newer for the combined examples. This first core-only example needs Rust 1.85 or newer.

```sh
cargo new thin-film
cd thin-film
```

Add these published dependencies to `Cargo.toml` under `[dependencies]`:

```toml
lamina-core = "=0.2.2"
ndarray = "0.17.2"
num-complex = "0.4.6"
```

Replace `src/main.rs` with:

```rust
use lamina_core::{
    CoordinateInput, Coordinates, InPlaneCoordinate, IncidentSide, MaterialStack,
    Polarisation, RealAxisEvaluator, Scatter2, SpectralCoordinate, Stack,
    material::Constant,
    units::{InverseLengthUnit, Length, LengthUnit},
};
use ndarray::arr0;
use num_complex::Complex64;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let air = Constant::new(1.0, 1.0);
    let film = Constant::new(2.25, 1.0); // relative epsilon = 2.25; index = 1.5
    let stack: MaterialStack<Complex64> = Stack::from_materials(air, air)
        .material_layer(film, Length::nanometres(500.0f64))
        .finalise();
    let system = Coordinates::new(
        SpectralCoordinate::VacuumWavelength(LengthUnit::Nanometre),
        InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
    );
    let input = CoordinateInput::intrinsic(system, arr0(1550.0), arr0(0.0))?;
    let response = RealAxisEvaluator::new(Scatter2::new())
        .evaluate(input, &stack, Polarisation::TransverseElectric)?;
    let power = response.power(IncidentSide::Left)?;
    let (r, t, a) = (power.reflectance()[()], power.transmittance()[()],
                     power.absorptance()[()]);
    assert!((r + t + a - 1.0).abs() < 1e-12);
    assert!(a.abs() < 1e-12);
    println!("R = {r:.8}, T = {t:.8}, A = {a:.8}");
    Ok(())
}
```

```sh
cargo run --release
```

This is air / 500 nm film (index 1.5) / air at a vacuum wavelength of 1550 nm, at normal incidence. `R`, `T` and `A` are reflected, transmitted and absorbed fractions of incident power. Expected `R = 0.00177376`, `T = 0.99822624`. Absorption should be zero to floating-point precision and `R + T = 1`.

The wavelength coordinate is explicitly in nanometres. The in-plane angular wavenumber is zero; its coordinate unit is per centimetre. The material constructor takes relative permittivity and permeability, not refractive index.

All dependencies resolve from crates.io; no sibling source checkout is required. Continue with [spectra and shared-layer design](../tutorials/design.md).
