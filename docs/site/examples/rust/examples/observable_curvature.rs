//! Public second-order power response: no finite differences in the solver.
use lamina_core::{
    Constant, CoordinateInput, Coordinates, DifferentiableMaterialStack, FiniteLayerIndex,
    InPlaneCoordinate, IncidentSide, Parameter, Polarisation, RealAxisEvaluator, Scatter2,
    SpectralCoordinate, Stack, Transfer2,
};
use lamina_units::{InverseLengthUnit, Length, LengthUnit};
use ndarray::arr0;
use num_complex::Complex64;
fn response(d: f64, transfer: bool) -> Result<[f64; 3], Box<dyn std::error::Error>> {
    let stack: DifferentiableMaterialStack<Complex64> =
        Stack::from_differentiable_materials(Constant::vacuum(), Constant::vacuum())
            .differentiable_layer(Constant::dielectric(2.25), Length::nanometres(d))
            .finalise();
    let input = CoordinateInput::intrinsic(
        Coordinates::new(
            SpectralCoordinate::VacuumWavelength(LengthUnit::Nanometre),
            InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
        ),
        arr0(1550.),
        arr0(0.),
    )?;
    macro_rules! solve {
        ($b:expr) => {{
            let result = RealAxisEvaluator::new($b).evaluate_second(
                input,
                &stack,
                Polarisation::TransverseElectric,
                Parameter::LayerThickness(FiniteLayerIndex::new(0)),
            )?;
            let p = result.power(IncidentSide::Left)?;
            [
                p.value().reflectance()[()],
                p.first().reflectance()[()],
                p.second().reflectance()[()],
            ]
        }};
    }
    Ok(if transfer {
        solve!(Transfer2::new())
    } else {
        solve!(Scatter2::new())
    })
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).ok_or("supply output CSV")?;
    let mut f = std::fs::File::create(name)?;
    use std::io::Write;
    writeln!(f, "thickness_nm,R,dR_per_nm,d2R_per_nm2")?;
    for d in (200..=600).step_by(4) {
        let r = response(d as f64, false)?;
        writeln!(f, "{d},{},{},{}", r[0], r[1], r[2])?;
    }
    let x = response(350., false)?;
    let y = response(350., true)?;
    for i in 0..3 {
        assert!((x[i] - y[i]).abs() < 1e-12);
    }
    let h = 0.01;
    let p = response(350. + h, false)?;
    let m = response(350. - h, false)?;
    assert!(((p[0] - m[0]) / (2. * h) - x[1]).abs() < 1e-9);
    assert!(((p[0] - 2. * x[0] + m[0]) / (h * h) - x[2]).abs() < 1e-9);
    println!(
        "Public second-order reflectance and curvature agree with independent differences and Transfer2/Scatter2"
    );
    Ok(())
}
