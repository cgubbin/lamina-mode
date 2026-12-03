//! Hyperbolic hBN film with a tilted optic axis; explicit coupled complex search.
#[path = "support/hbn.rs"]
mod hbn;
use hbn::*;
use lamina_core::{
    AnalyticalTensorMaterialHandle, Channel, FieldSampling, LayerSampling, Rotation, Scatter4,
    Stack, Transfer4,
};
use lamina_materials::PrincipalAxes;
use lamina_mode::*;
use lamina_units::Length;
use std::{fs, io::Write, path::Path};
fn film(theta: f64) -> ModeStack {
    let medium = Region::oriented(
        AnalyticalTensorMaterialHandle::new(PrincipalAxes::uniaxial(
            phonon(4.87, 1370., 1610., 0.),
            phonon(2.95, 780., 830., 0.),
        )),
        Rotation::from_optic_axis(theta, std::f64::consts::FRAC_PI_4),
    );
    Stack::builder(air(), air())
        .layer(medium, Length::nanometres(100.))
        .finalise()
}
fn solve(theta: f64, guess: f64, transfer: bool) -> Result<ModePoint, Box<dyn std::error::Error>> {
    let k0 = k0_of(1501.);
    let z = 0.5 * ((guess / k0).powi(2) - 1.).ln();
    let radius = 0.08;
    macro_rules! search {
        ($backend:expr) => {{
            let p = PropagationProblem::with_backend(film(theta), k0, Channel::Coupled, $backend)?;
            let d = p.domain(
                ConformalRegion::new(z - radius, z + radius, -radius, radius)?,
                ReferenceSelection::Sheet(CoordinateSheet::Principal),
                Default::default(),
                AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
            )?;
            p.plan(vec![d], vec![])?.solve(
                Default::default(),
                Default::default(),
                Default::default(),
            )?
        }};
    }
    let report = if transfer {
        search!(Transfer4::new())
    } else {
        search!(Scatter4::new())
    };
    if report.observations().len() != 1 {
        return Err(format!("theta={theta}, expected one root: {report:?}").into());
    }
    Ok(report.observations()[0].clone())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).ok_or("supply output directory")?;
    let out = Path::new(&name);
    fs::create_dir_all(out)?;
    let mut f = fs::File::create(out.join("rotated-hyperbolic.csv"))?;
    writeln!(
        f,
        "theta_deg,beta_rad_per_m,n_eff,backend_relative_difference,mirror_relative_difference,signed_power_w_per_m"
    )?;
    let mut guess = 31.373 * k0_of(1501.);
    for deg in 0..=24 {
        let theta = (deg as f64).to_radians();
        let point = solve(theta, guess, false)?;
        let beta = point.physical_coordinate();
        assert!(beta.im.abs() < 1e-8 * beta.re);
        let reference = solve(theta, beta.re, true)?.physical_coordinate();
        let mirror = solve(-theta, beta.re, false)?.physical_coordinate();
        assert!((reference - beta).norm() / beta.norm() < 1e-8);
        assert!((mirror - beta).norm() / beta.norm() < 1e-8);
        let sampling =
            FieldSampling::new().layer(0, LayerSampling::uniform_with_boundaries(201, true, true));
        let profile = point.hybrid_power_profile_with(&Scatter4::new(), &sampling)?;
        writeln!(
            f,
            "{deg},{},{},{},{},{}",
            beta.re * 100.,
            beta.re / k0_of(1501.),
            (reference - beta).norm() / beta.norm(),
            (mirror - beta).norm() / beta.norm(),
            profile.signed_power_w_per_m
        )?;
        if deg == 12 {
            let q = profile.fields.quantity();
            let mut ff = fs::File::create(out.join("rotated-hyperbolic-fields.csv"))?;
            writeln!(
                ff,
                "z_nm,Ex_re,Ex_im,Ey_re,Ey_im,Ez_re,Ez_im,Hx_scaled_re,Hx_scaled_im,Hy_scaled_re,Hy_scaled_im,Hz_scaled_re,Hz_scaled_im"
            )?;
            for i in 0..q.electric().x().len() {
                write!(
                    ff,
                    "{}",
                    i as f64 * 100. / (q.electric().x().len() - 1) as f64
                )?;
                for v in [
                    q.electric().x(),
                    q.electric().y(),
                    q.electric().z(),
                    q.magnetic().x(),
                    q.magnetic().y(),
                    q.magnetic().z(),
                ] {
                    write!(ff, ",{},{}", v[i].re, v[i].im)?;
                }
                writeln!(ff)?;
            }
        }
        guess = beta.re;
    }
    println!(
        "Rotated hyperbolic mode: 25 counted coupled searches, backend/mirror controls and unit-power fields passed"
    );
    Ok(())
}
