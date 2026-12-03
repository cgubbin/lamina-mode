//! Outgoing cavity QNM, coordinate-specific normalization and independent Green residue.
#[path = "support/pole_fixtures.rs"]
mod fixtures;
#[path = "support/pole_material.rs"]
mod material;
#[path = "support/pole_green.rs"]
mod reference;
use lamina_core::{ExteriorSampling, FieldSampling, LayerSampling, Polarisation, Scatter2};
use lamina_mode::*;
use lamina_units::Length;
use std::{fs, io::Write, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).ok_or("supply output directory")?;
    let out = Path::new(&name);
    fs::create_dir_all(out)?;
    let point = fixtures::cavity(Polarisation::TransverseElectric, true)?;
    let signature = point.signature().map_err(Clone::clone)?;
    let mode = point.normalize_with(
        Scatter2::new(),
        PoleVariable::K0AtFixedBeta,
        AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
        Default::default(),
        FieldRecoverySettings {
            characteristic_limit: 1e-5,
            ..Default::default()
        },
    )?;
    let sample = |z: f64| {
        if z < 0. {
            FieldSampling::new().left_exterior(ExteriorSampling::point(Length::centimetres(-z)))
        } else if z > 0.3 {
            FieldSampling::new()
                .right_exterior(ExteriorSampling::point(Length::centimetres(z - 0.3)))
        } else {
            FieldSampling::new().layer(0, LayerSampling::point(Length::centimetres(z)))
        }
    };
    let mut f = fs::File::create(out.join("qnm-cavity-fields.csv"))?;
    writeln!(f, "z_cm,Ey_re,Ey_im")?;
    for i in 0..181 {
        let z = -0.3 + i as f64 * 0.9 / 180.;
        let fields = mode.fields(&sample(z))?;
        let e = fields.fields.quantity().electric().y()[0];
        writeln!(f, "{z},{},{}", e.re, e.im)?;
    }
    let z = [-0.01, 0.07];
    let mut psi = vec![];
    for a in z {
        psi.push(mode.fields(&sample(a))?.fields.quantity().electric().y()[0]);
    }
    let predicted = psi[0] * psi[1];
    let stack = reference::scalar_stack(point.provenance().stack());
    let actual = reference::contour_residue(
        &stack,
        *signature,
        true,
        Polarisation::TransverseElectric,
        z,
        signature.k0.norm() * 1e-4,
        128,
    );
    let error = (predicted - actual).norm() / actual.norm();
    assert!(error < 1e-7);
    let exact = Complex::new(std::f64::consts::PI / 0.6, -21_f64.ln() / 1.2);
    assert!((signature.k0 - exact).norm() < 1e-8);
    fs::write(
        out.join("qnm-cavity.json"),
        format!(
            "{{\"k0_re_per_cm\":{},\"k0_im_per_cm\":{},\"N_re\":{},\"N_im\":{},\"relative_green_residue_error\":{error},\"predicted_residue\":[{},{}],\"contour_residue\":[{},{}]}}\n",
            signature.k0.re,
            signature.k0.im,
            mode.normalization.total.re,
            mode.normalization.total.im,
            predicted.re,
            predicted.im,
            actual.re,
            actual.im
        ),
    )?;
    println!(
        "Outgoing QNM {:?}; normalized field product agrees with independent Green contour to {error}",
        signature.k0
    );
    Ok(())
}
