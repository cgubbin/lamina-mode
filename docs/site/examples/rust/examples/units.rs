fn main() {
use lamina_units::Wavelength;
let wavelength = Wavelength::nanometres(1550.0_f64);
let k0 = wavelength.vacuum_wavenumber().vacuum_angular_wavenumber();
let expected = 2.0 * std::f64::consts::PI / 1.55e-4;
assert!((k0.as_inverse_centimetres() - expected).abs() < 1e-6);
}
