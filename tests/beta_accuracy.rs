//! Retained pole evidence versus independent weak-attenuation references.
use lamina_core::{Constant, Polarisation, Scatter2, Stack, Transfer2};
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
fn weak_imaginary_components_are_unresolved_without_discarding_counted_roots() {
    for (t, im, resolved) in [
        (0.5e-6, [1e-7, 1e-3], true),
        (1e-6, [1e-12, 1e-6], true),
        (2e-6, [1e-20, 1e-10], false),
        (2e-6, [1e-16, 1e-6], false),
    ] {
        let (stack, request) = problem(t, im);
        let basis = modal_basis_in_window_with(&Scatter2::new(), stack, request).unwrap();
        assert_eq!(basis.status, BasisStatus::Complete);
        let point = &basis
            .modes
            .iter()
            .find(|m| m.point.physical_coordinate().re > 0.)
            .unwrap()
            .point;
        let before = point.physical_coordinate();
        let evidence = point.evidence();
        let q = point
            .beta_accuracy_with(Scatter2::new(), assumption(), Default::default())
            .unwrap();
        assert!(q.real.require_value().is_ok());
        assert_eq!(
            q.imaginary.resolution == ComponentResolution::EstimatedResolved,
            resolved
        );
        assert_eq!(q.imaginary.require_value().is_ok(), resolved);
        assert_eq!(before, point.physical_coordinate());
        assert_eq!(evidence.value, point.evidence().value);
        if resolved {
            // Independent 90-digit scalar Maxwell roots, rounded to f64.
            let reference_im = if t < 0.75e-6 {
                1.848_508_248_942_326_4e-5
            } else {
                8.707_444_968_441_698e-10
            };
            let n = before / point.signature().unwrap().k0;
            assert!((n.im / reference_im - 1.0).abs() < 1e-6);
        }
        if !resolved {
            let n = before / point.signature().unwrap().k0;
            // Independent 60/90-digit reference: true Im(n)=1.932...e-18.
            assert!(n.im > 20. * 1.932e-18);
        }
        assert!(matches!(
            point.beta_accuracy_with(Transfer2::new(), assumption(), Default::default()),
            Err(BetaAccuracyError::BackendMismatch { .. })
        ));
        assert!(matches!(
            point.beta_accuracy_with(
                Scatter2::new(),
                assumption(),
                BetaAccuracySettings {
                    relative_tolerance: f64::NAN,
                    ..Default::default()
                }
            ),
            Err(BetaAccuracyError::InvalidSettings)
        ));
    }
}

#[test]
fn recovery_backend_does_not_replace_the_retained_search_gauge() {
    let (stack, request) = problem(0.5e-6, [1e-7, 1e-3]);
    let basis = modal_basis_in_window_with(&Transfer2::new(), stack, request).unwrap();
    let point = &basis.modes[0].point;
    let q = point
        .beta_accuracy_with(Scatter2::new(), assumption(), Default::default())
        .unwrap();
    assert!(q.imaginary.require_value().is_ok());
    assert_eq!(
        q.physical_evidence.source_backend,
        q.physical_evidence.evaluation_backend
    );
}

#[test]
fn coupled_transfer_search_uses_its_own_physical_derivative() {
    let (stack, mut request) = problem(0.5e-6, [1e-7, 1e-3]);
    request.family = ModeFamily::All;
    let point =
        match coupled_modal_basis_in_window_with(&lamina_core::Scatter4::new(), stack, request) {
            Ok(basis) => basis.modes[0].point.clone(),
            Err(ModalBasisError::Postprocessing(failure)) => failure.accepted[0].clone(),
            Err(error) => panic!("{error:?}"),
        };
    let quality = point.beta_accuracy_with(
        lamina_core::Transfer4::new(),
        assumption(),
        Default::default(),
    );
    let q = quality.unwrap();
    assert!(q.imaginary.require_value().is_ok());
    assert_eq!(
        q.physical_evidence.source_backend,
        q.physical_evidence.evaluation_backend
    );
}
