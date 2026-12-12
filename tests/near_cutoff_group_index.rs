//! Coupled derivative conformance against independent symmetric-slab dispersion.
use lamina_core::{Channel, Constant, Polarisation, Scatter2, Scatter4, Stack, Transfer4};
use lamina_mode::*;
use lamina_units::Length;
fn cm(x: f64) -> Length<f64> {
    Length::centimetres(x)
}
fn stack() -> ModeStack {
    Stack::from_analytical_materials(Constant::dielectric(2.25), Constant::dielectric(2.25))
        .analytical_layer(Constant::dielectric(12.0), cm(0.5e-4))
        .finalise()
        .into()
}
fn window(wavelength: f64, family: ModeFamily) -> GuidedWindow {
    let k = std::f64::consts::TAU / wavelength;
    GuidedWindow {
        wavelength: cm(wavelength),
        family,
        direction: GuidedDirection::Forward,
        abs_beta: [0.0, 3.5 * k],
        cutoff_margin: 1e-6 * k,
        phase_tolerance: 1e-10,
        max_subdivisions: 1000,
        refinement: Default::default(),
        assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
    }
}
// Differentiate h*d - 2 atan(A*q/h) = m*pi, independent of the multilayer backend.
fn slab_group(k: f64, b: f64, tm: bool) -> f64 {
    let h = (12.0 * k * k - b * b).sqrt();
    let q = (b * b - 2.25 * k * k).sqrt();
    let a = if tm { 12.0 / 2.25 } else { 1.0 };
    let slope = |dk: f64, db: f64| {
        let dh = (12.0 * k * dk - b * db) / h;
        let dq = (b * db - 2.25 * k * dk) / q;
        dh * 0.5e-4 - 2.0 * a * (dq / h - q * dh / (h * h)) / (1.0 + (a * q / h).powi(2))
    };
    -slope(1.0, 0.0) / slope(0.0, 1.0)
}
#[test]
fn coupled_group_index_retains_certificate_near_cutoff_in_both_directions() {
    for (wavelength, direction) in [1.50e-4, 1.55e-4, 1.559e-4]
        .into_iter()
        .flat_map(|w| [GuidedDirection::Forward, GuidedDirection::Backward].map(|d| (w, d)))
    {
        let k = std::f64::consts::TAU / wavelength;
        let mut request = window(wavelength, ModeFamily::All);
        request.direction = direction;
        let basis = enumerate_guided_modes_with(Scatter4::new(), stack(), request).unwrap();
        assert!(basis.is_complete(), "{:?}", basis.unresolved);
        assert!(basis.modes.len() >= 6);
        for (p, label) in basis.modes.iter().zip(&basis.labels) {
            assert_eq!(p.provenance().channel(), Channel::Coupled);
            let b = p.signature().unwrap().k_parallel.re;
            let expected = slab_group(k, b, *label == ModeLabel::TransverseMagnetic);
            for group in [
                p.hybrid_group_index_with(&Scatter4::new()).unwrap(),
                p.hybrid_group_index_with(&Transfer4::new()).unwrap(),
            ] {
                assert!(
                    group.relative_discrepancy < 1e-8,
                    "{wavelength} {b} {group:?}"
                );
                assert!(
                    (group.value - expected).abs() < 1e-9 * expected.abs(),
                    "{group:?} expected {expected}"
                );
            }
            if wavelength == 1.55e-4 && (b.abs() / k - 1.5000592682950787).abs() < 1e-10 {
                let group = p.hybrid_group_index_with(&Scatter4::new()).unwrap();
                let reference = 1.516_494_340_461_857_5 * b.signum();
                assert!((group.value - reference).abs() < 1e-10);
            }
        }
    }
}
#[test]
fn separable_seed_keeps_coupling_perturbation_eligibility() {
    let s = stack();
    let w = 1.55e-4;
    let coupled =
        enumerate_guided_modes_with(Scatter4::new(), s.clone(), window(w, ModeFamily::All))
            .unwrap();
    let mut direction = HybridPerturbation::none(&s);
    direction.tensor_rates[1][0][0][1] = Complex::ONE;
    direction.tensor_rates[1][0][1][0] = Complex::ONE;
    for p in &coupled.modes {
        let rate = p
            .hybrid_beta_rate_with(&Scatter4::new(), &direction)
            .unwrap();
        // An off-diagonal perturbation of an isolated pure-family seed has zero first-order eigenvalue shift.
        assert!(rate.beta_rate.norm() < 1e-8);
    }
    let scalar = enumerate_guided_modes_with(
        Scatter2::new(),
        s,
        window(w, Polarisation::TransverseElectric.into()),
    )
    .unwrap();
    assert!(matches!(
        scalar.modes[0].hybrid_beta_rate_with(&Scatter4::new(), &direction),
        Err(HybridFieldError::CouplesPolarisations { .. })
    ));
}
