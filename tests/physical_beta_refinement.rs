//! Retained pole evidence versus independent weak-attenuation references.
use lamina_core::{Constant, Polarisation, Scatter2, Stack};
use lamina_mode::*;
use lamina_units::Length;
fn metres(v: f64) -> Length<f64> {
    Length::centimetres(v / 0.01)
}
fn problem(t: f64, im: [f64; 2]) -> (ModeStack, ModalBasisRequest) {
    let wavelength = metres(1.55e-6);
    let k0 = std::f64::consts::TAU / wavelength.as_centimetres();
    let stack: ModeStack = Stack::from_analytical_materials(
        Constant::dielectric(12.115030377941348),
        Constant::vacuum(),
    )
    .analytical_layer(Constant::dielectric(2.097725277899366), metres(t))
    .analytical_layer(Constant::dielectric(12.115030377941348), metres(0.22e-6))
    .analytical_layer(Constant::dielectric(2.097725277899366), metres(1e-6))
    .finalise()
    .into();
    let cover = ModalWindow::covering(
        stack.clone(),
        wavelength,
        [2.84 * k0, 2.86 * k0],
        im.map(|v| v * k0),
        [Some(ExteriorSheet::Improper), Some(ExteriorSheet::Proper)],
    )
    .unwrap();
    let mut request = ModalBasisRequest::new(
        wavelength,
        Polarisation::TransverseElectric.into(),
        cover.window,
    );
    request.recovery.policy = FieldRecoveryPolicy::FiniteDistance;
    (stack, request)
}
fn assumption() -> LocalAnalyticityAssumption {
    LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness
}
#[test]
fn physical_finishing_resolves_both_weak_windows_without_mutating_sources() {
    for (t, im, reference) in [
        (0.5e-6, [1e-7, 1e-3], 1.8485082489423264e-5),
        (1e-6, [1e-12, 1e-6], 8.707444968441698e-10),
        (2e-6, [1e-20, 1e-10], 1.932032514749117e-18),
        (2e-6, [1e-16, 1e-6], 1.932032514749117e-18),
    ] {
        let (stack, request) = problem(t, im);
        let basis = modal_basis_in_window_with(&Scatter2::new(), stack, request).unwrap();
        let p = &basis
            .modes
            .iter()
            .find(|m| m.point.physical_coordinate().re > 0.)
            .unwrap()
            .point;
        let before = p.physical_coordinate();
        let native = p.evidence();
        let result = p.refine_beta_with(assumption(), Default::default());
        let r = result.unwrap_or_else(|e| {
            panic!(
                "t={t} im={im:?}: {e:?} enclosure={:?} provenance={:?}",
                p.enclosure(),
                p.provenance().requested_bounds()
            )
        });
        let n = r.beta_per_cm / r.k0_per_cm;
        assert!(
            (n.im / reference - 1.0).abs() < 1e-6,
            "{n:?} reference {reference}"
        );
        assert!(r.imaginary.require_value().is_ok());
        assert_eq!(p.physical_coordinate(), before);
        assert_eq!(p.evidence().value, native.value);
        assert_eq!(r.original.physical_coordinate(), before);
    }
}

#[test]
fn guided_scalar_and_coupled_seeds_retain_their_channel_and_real_axis_evidence() {
    use lamina_core::{Channel, Scatter4};
    let wavelength = metres(1.55e-6);
    let k = std::f64::consts::TAU / wavelength.as_centimetres();
    let stack: ModeStack =
        Stack::from_analytical_materials(Constant::dielectric(2.25), Constant::dielectric(2.25))
            .analytical_layer(Constant::dielectric(12.0), metres(0.5e-6))
            .finalise()
            .into();
    let window = |family| GuidedWindow {
        wavelength,
        family,
        direction: GuidedDirection::Forward,
        abs_beta: [0.0, 3.5 * k],
        cutoff_margin: 1e-6 * k,
        phase_tolerance: 1e-10,
        max_subdivisions: 1000,
        refinement: Default::default(),
        assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
    };
    let coupled =
        enumerate_guided_modes_with(Scatter4::new(), stack.clone(), window(ModeFamily::All))
            .unwrap();
    assert!(!coupled.modes.is_empty());
    for p in &coupled.modes {
        let finished = p
            .refine_beta_with(assumption(), Default::default())
            .unwrap();
        assert_eq!(finished.original.provenance().channel(), Channel::Coupled);
        assert!(finished.real_axis_enforced);
        assert_eq!(finished.beta_per_cm.im, 0.0);
        let scalar = enumerate_guided_modes_with(
            Scatter2::new(),
            stack.clone(),
            window(finished.polarisation.into()),
        )
        .unwrap();
        let s = scalar
            .modes
            .iter()
            .min_by(|a, b| {
                (a.physical_coordinate() - finished.beta_per_cm)
                    .norm()
                    .total_cmp(&(b.physical_coordinate() - finished.beta_per_cm).norm())
            })
            .unwrap();
        assert!((finished.beta_per_cm.re - s.physical_coordinate().re).abs() < 1e-9 * k);
    }
}

#[test]
fn failed_finishing_retains_original_point_and_budget_evidence() {
    let (stack, request) = problem(2e-6, [1e-20, 1e-10]);
    let basis = modal_basis_in_window_with(&Scatter2::new(), stack, request).unwrap();
    let p = &basis.modes[0].point;
    let settings = PhysicalBetaRefinementSettings {
        max_updates: 2,
        accuracy: BetaAccuracySettings {
            relative_tolerance: 1e-30,
            ..Default::default()
        },
        ..Default::default()
    };
    let error = p.refine_beta_with(assumption(), settings).unwrap_err();
    assert_eq!(
        error.original.physical_coordinate(),
        p.physical_coordinate()
    );
    let PhysicalBetaRefinementError::NonConverged { last } = error.cause else {
        panic!("{:?}", error.cause)
    };
    assert_eq!(last.updates, 2);
    assert_eq!(last.evaluations, 3);
    assert!(last.beta_per_cm.re.is_finite());
}

#[test]
fn finishing_preserves_a_transfer_search_gauge_and_matches_the_scattering_reference() {
    use lamina_core::Transfer2;
    let (stack, request) = problem(0.5e-6, [1e-7, 1e-3]);
    let basis = modal_basis_in_window_with(&Scatter2::new(), stack.clone(), request).unwrap();
    let source = &basis.modes[0].point;
    let k = source.signature().unwrap().k0.re;
    let problem = PropagationProblem::with_backend(
        stack,
        k,
        Polarisation::TransverseElectric,
        Transfer2::new(),
    )
    .unwrap();
    let provenance = source.provenance();
    let reference = source
        .refine_beta_with(assumption(), Default::default())
        .unwrap();
    for sign in [-1.0, 1.0] {
        let selection = ReferenceSelection::Coordinate {
            reference: provenance.reference(),
            coordinate: sign * provenance.reference_coordinate(),
        };
        let domain = problem
            .domain(
                provenance.requested_bounds(),
                selection,
                ConformalChartConfig::default(),
                provenance.assumption(),
            )
            .unwrap();
        let report = problem
            .plan(vec![domain], vec![])
            .unwrap()
            .solve(Default::default(), Default::default(), Default::default())
            .unwrap();
        let point = report
            .observations()
            .iter()
            .find(|p| sign * p.physical_coordinate().re > 0.0)
            .unwrap()
            .clone();
        assert_eq!(point.backend(), std::any::type_name::<Transfer2>());
        let finished = point
            .refine_beta_with(assumption(), Default::default())
            .unwrap();
        assert_eq!(finished.original.backend(), point.backend());
        assert!((finished.beta_per_cm.im / (sign * reference.beta_per_cm.im) - 1.0).abs() < 1e-6);
    }
}
