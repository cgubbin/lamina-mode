//! Builds and solves an asymmetric slab using only `lamina_mode`, then checks
//! every TE mode's propagation constant against the analytic dispersion
//! relation. Exits non-zero on any mismatch.
use lamina_mode::core::Stack;
use lamina_mode::prelude::*;
use std::f64::consts::PI;

/// TE slab, cladding permittivities `e_l`, `e_r`, core `e_c`, thickness `d`:
/// q d = mπ + atan(p/q) + atan(r/q). Bisection on β for order `m`.
fn analytic_te(k0: f64, e_l: f64, e_c: f64, e_r: f64, d: f64, m: usize) -> f64 {
    let f = |b: f64| {
        let q = (e_c * k0 * k0 - b * b).sqrt();
        let p = (b * b - e_l * k0 * k0).sqrt();
        let r = (b * b - e_r * k0 * k0).sqrt();
        q * d - m as f64 * PI - (p / q).atan() - (r / q).atan()
    };
    let (mut lo, mut hi) = (
        k0 * e_l.max(e_r).sqrt() * (1. + 1e-12),
        k0 * e_c.sqrt() * (1. - 1e-12),
    );
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0. { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (e_l, e_c, e_r, d_cm, wavelength_cm) = (1.0, 4.0, 2.25, 1.2, 1.0);
    let k0 = 2. * PI / wavelength_cm;
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::dielectric(e_r))
        .analytical_layer(Constant::dielectric(e_c), Length::centimetres(d_cm))
        .finalise();
    let basis = enumerate_guided_modes(
        stack,
        GuidedWindow::new(
            Length::centimetres(wavelength_cm),
            Polarisation::TransverseElectric,
        ),
    )?;
    if !basis.is_complete() {
        return Err(format!("enumeration incomplete: {:?}", basis.unresolved).into());
    }
    if basis.modes.is_empty() {
        return Err("no guided modes found".into());
    }
    for (m, point) in basis.modes.iter().enumerate() {
        let beta: Complex = point.physical_coordinate();
        let exact = analytic_te(k0, e_l, e_c, e_r, d_cm, m);
        let err = (beta.re - exact).abs() / exact;
        println!(
            "TE{m}: n_eff = {:.12}, analytic {:.12}, rel. err {err:.1e}",
            beta.re / k0,
            exact / k0
        );
        if err > 1e-9 || beta.im.abs() > 1e-9 * exact {
            return Err(format!("TE{m} disagrees with the analytic relation").into());
        }
    }
    Ok(())
}
