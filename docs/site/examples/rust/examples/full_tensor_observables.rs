//! General complex epsilon/mu and derivative propagation into Jones/power/layer observables.
use lamina_core::{
    AnalyticalMaterialHandle, AnalyticalMaterialRegion, AnalyticalTensorMaterialHandle,
    AnalyticalTensorStack, Channel, Constant, Constitutive, CoordinateInput, Coordinates,
    FiniteLayerIndex, InPlaneCoordinate, IncidentSide, Parameter, ProjectJonesAmplitudes,
    RealAxisEvaluator, Rotation, ScalarAlgebra, Scatter4, SpectralCoordinate, Stack, Transfer4,
};
use lamina_materials::ConstantTensor;

use lamina_units::{InverseLengthUnit, Length, LengthUnit};
use ndarray::arr0;
use num_complex::Complex64 as C;
fn stack(d: f64) -> AnalyticalTensorStack<C> {
    let c = |x, y| C::new(x, y);
    let epsilon = [
        [c(3.8, 0.06), c(0.35, 0.), c(0.25, 0.)],
        [c(0.35, 0.), c(4.6, 0.06), c(0.3, 0.)],
        [c(0.25, 0.), c(0.3, 0.), c(5.2, 0.06)],
    ];
    let mu = [[1.15, 0.04, 0.02], [0.04, 1.05, 0.03], [0.02, 0.03, 1.1]].map(|r| r.map(C::from));
    let material = ConstantTensor::new(epsilon, mu).unwrap();
    let film = Constitutive::oriented(
        AnalyticalTensorMaterialHandle::new(material),
        Rotation::identity(),
    );
    let air: AnalyticalMaterialRegion<C> = AnalyticalMaterialHandle::new(Constant::vacuum()).into();
    Stack::builder(air.clone(), air)
        .layer(film, Length::nanometres(d))
        .finalise()
}
fn input(w: f64) -> CoordinateInput<f64, ndarray::Ix0> {
    CoordinateInput::intrinsic(
        Coordinates::new(
            SpectralCoordinate::VacuumWavelength(LengthUnit::Nanometre),
            InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
        ),
        arr0(w),
        arr0(15000.),
    )
    .unwrap()
}
// First-order raw coupled power projections preserve derivative jets.
fn evaluate(
    w: f64,
    d: f64,
    transfer: bool,
) -> Result<([f64; 4], [C; 2]), Box<dyn std::error::Error>> {
    let s = stack(d);
    macro_rules! sample {
        ($b:expr) => {{
            let evaluator = RealAxisEvaluator::new($b);
            let response = evaluator.evaluate_first(
                input(w),
                &s,
                Channel::Coupled,
                Parameter::LayerThickness(FiniteLayerIndex::new(0)),
            )?;
            let (solution, _) = response.into_parts();
            let power = solution.power(IncidentSide::Left);
            let r = [
                power.reflectance()[0].value()[()],
                power.reflectance()[0].first()[()],
                power.absorptance()[0].value()[()],
                power.absorptance()[0].first()[()],
            ];
            let j = solution
                .entries()
                .project_jones_amplitudes(solution.context(), IncidentSide::Left);
            let retained = evaluator.retain_first(
                input(w),
                &s,
                Channel::Coupled,
                Parameter::LayerThickness(FiniteLayerIndex::new(0)),
            )?;
            let layers = retained
                .workspace()
                .layer_power(IncidentSide::Left, 0)
                .ok_or("layer power unavailable")?;
            let a = layers.iter().next().unwrap().absorbed();
            assert!((a.value()[()] - r[2]).abs() < 1e-10);
            assert!((a.first()[()] - r[3]).abs() < 1e-10);
            let t = j.transmission(0, 1).unwrap();
            (r, [t.value()[()], t.first()[()]])
        }};
    }
    Ok(if transfer {
        sample!(Transfer4::new())
    } else {
        sample!(Scatter4::new())
    })
}
fn isotropic_control() -> Result<(), Box<dyn std::error::Error>> {
    let s: lamina_core::MaterialStack<C> =
        Stack::from_materials(Constant::vacuum(), Constant::vacuum())
            .material_layer(Constant::dielectric(2.25), Length::nanometres(300.))
            .finalise();
    let mut reference = vec![];
    for pol in [
        lamina_core::Polarisation::TransverseElectric,
        lamina_core::Polarisation::TransverseMagnetic,
    ] {
        let a = RealAxisEvaluator::new(lamina_core::Scatter2::new())
            .evaluate(input(1550.), &s, pol)?
            .power(IncidentSide::Left)?
            .reflectance()[()];
        let b = RealAxisEvaluator::new(lamina_core::Transfer2::new())
            .evaluate(input(1550.), &s, pol)?
            .power(IncidentSide::Left)?
            .reflectance()[()];
        assert!((a - b).abs() < 1e-12);
        reference.push(a);
    }
    reference.sort_by(f64::total_cmp);
    macro_rules! values {
        ($backend:expr) => {{
            let (solution, _) = RealAxisEvaluator::new($backend)
                .evaluate(input(1550.), &s, Channel::Coupled)?
                .into_parts();
            let power = solution.power(IncidentSide::Left);
            let mut r: Vec<f64> = power.reflectance().iter().map(|v| v.value()[()]).collect();
            r.sort_by(f64::total_cmp);
            r
        }};
    }
    for r in [values!(Scatter4::new()), values!(Transfer4::new())] {
        for i in 0..2 {
            assert!((r[i] - reference[i]).abs() < 1e-12);
        }
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    isotropic_control()?;
    let out = std::env::args().nth(1).ok_or("supply output CSV")?;
    let mut f = std::fs::File::create(out)?;
    use std::io::Write;
    writeln!(
        f,
        "wavelength_nm,R,dR_per_nm,absorbed,dA_per_nm,t01_re,t01_im,dt01_re_per_nm,dt01_im_per_nm"
    )?;
    for w in (1200..=1900).step_by(10) {
        let (r, t) = evaluate(w as f64, 300., false)?;
        writeln!(
            f,
            "{w},{},{},{},{},{},{},{},{}",
            r[0], r[1], r[2], r[3], t[0].re, t[0].im, t[1].re, t[1].im
        )?;
    }
    let (r, t) = evaluate(1550., 300., false)?;
    let (rt, tt) = evaluate(1550., 300., true)?;
    for i in 0..4 {
        assert!((r[i] - rt[i]).abs() < 1e-9);
    }
    for i in 0..2 {
        assert!((t[i] - tt[i]).norm() < 1e-9);
    }
    let h = 0.01;
    let (p, tp) = evaluate(1550., 300. + h, false)?;
    let (m, tm) = evaluate(1550., 300. - h, false)?;
    for i in [0, 2] {
        let first = (p[i] - m[i]) / (2. * h);
        assert!((first - r[i + 1]).abs() < 1e-9);
    }
    assert!(((tp[0] - tm[0]) / (2. * h) - t[1]).norm() < 1e-9);
    println!(
        "Full complex epsilon/mu: Jones, power and layer absorption derivatives match finite differences and both 4x4 kernels"
    );
    Ok(())
}
