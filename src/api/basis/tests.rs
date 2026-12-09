use super::super::integration::{Sample, unconjugated};
use super::*;
use lamina_core::{Constant, Scatter4, Stack, Wall, WallKind};

const K: f64 = TAU;

fn cm(x: f64) -> Length<f64> {
    Length::centimetres(x)
}

fn walled(kind: WallKind) -> ModeStack {
    Stack::from_analytical_materials(Constant::dielectric(2.25), Constant::dielectric(1.0))
        .analytical_layer(Constant::dielectric(4.0), cm(0.6))
        .left_termination(Wall::new(kind, cm(-0.4)))
        .right_termination(Wall::new(kind, cm(1.1)))
        .finalise()
        .into()
}

fn request(polarisation: Polarisation) -> ModalBasisRequest {
    ModalBasisRequest::new(
        cm(1.0),
        ModeFamily::Polarised(polarisation),
        ModalWindow::forward(2.05 * K, 2.0 * K, 0.03 * K),
    )
}

/// Everything a basis returns, as bits.
fn fingerprint(basis: &ModalBasis) -> Vec<u64> {
    let sampling = FieldSampling::new()
        .layer(0, lamina_core::LayerSampling::uniform(7))
        .left_exterior(lamina_core::ExteriorSampling::uniform(3, cm(0.4)));
    let mut bits = vec![basis.expected.unwrap_or(usize::MAX) as u64];
    for mode in &basis.modes {
        let beta = mode.point.physical_coordinate();
        bits.extend([beta.re.to_bits(), beta.im.to_bits()]);
        let fields = mode
            .fields_with(Scatter2::new(), &sampling, basis.request.recovery)
            .unwrap();
        bits.extend(
            fields
                .iter()
                .flatten()
                .flat_map(|v| [v.re.to_bits(), v.im.to_bits()]),
        );
    }
    bits.extend(basis.groups.iter().flatten().map(|&i| i as u64));
    bits
}

#[test]
fn reversed_traversal_and_rescaled_seeds_give_identical_bases() {
    for (kind, polarisation) in [
        (WallKind::PerfectElectric, Polarisation::TransverseElectric),
        (WallKind::PerfectMagnetic, Polarisation::TransverseMagnetic),
    ] {
        let backend = Scatter2::new();
        let forward = solve(&backend, walled(kind), request(polarisation), false).unwrap();
        assert_eq!(forward.status, BasisStatus::Complete);
        let reversed = solve(&backend, walled(kind), request(polarisation), true).unwrap();
        let mut seeded = request(polarisation);
        seeded.recovery.amplitude = Complex::new(-3.7e4, 2.2e-3);
        let seeded = solve(&backend, walled(kind), seeded, false).unwrap();
        let base = fingerprint(&forward);
        assert_eq!(base, fingerprint(&reversed));
        assert_eq!(base, fingerprint(&seeded));
        eprintln!(
            "{polarisation:?} {kind:?}: {} modes identical under reversed traversal and seed rescaling",
            forward.found()
        );
    }
}

fn mirror(a: &Sample) -> Sample {
    [-a[0], a[1], a[2], a[3], -a[4], -a[5]]
}

fn paired_with_mirror(a: &Sample, b: &Sample) -> Complex {
    unconjugated(a, &mirror(b))
}

/// R(a, b) = −4 ⟨a, M b⟩ for the merged antisymmetric flux, so the backward
/// partner b = σ M f of a unit-power guided mode gives R = −4σ W/m.
#[test]
fn reciprocity_flux_is_minus_four_unconjugated_pairings_with_the_mirror() {
    use super::super::overlap::integrate_guided_flux;
    let stack = Stack::from_analytical_materials(Constant::dielectric(2.25), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.0), cm(0.5))
        .finalise();
    let backend = Scatter2::new();
    let registration = GuidedOverlapRegistration {
        origins_cm: [0.0, 0.0],
    };
    let settings = FieldRecoverySettings::default();
    for (polarisation, merged) in [
        (Polarisation::TransverseElectric, -4.0),
        (Polarisation::TransverseMagnetic, 4.0),
    ] {
        let modes = |direction| {
            let window = GuidedWindow {
                wavelength: cm(1.0),
                family: polarisation.into(),
                direction,
                abs_beta: [1.5 * K, 1.999 * K],
                cutoff_margin: 1e-8,
                phase_tolerance: 1e-11,
                max_subdivisions: 1000,
                refinement: Default::default(),
                assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
            };
            enumerate_guided_modes(stack.clone(), window).unwrap().modes
        };
        let (forward, backward) = (
            modes(GuidedDirection::Forward),
            modes(GuidedDirection::Backward),
        );
        assert!(!forward.is_empty() && forward.len() == backward.len());
        for (f, b) in forward.iter().zip(&backward) {
            let flux = guided_reciprocity_with(&backend, [f, b], registration, settings)
                .unwrap()
                .flux_w_per_m;
            let integrate = |modes, density| {
                integrate_guided_flux(&backend, modes, registration, settings, density)
                    .unwrap()
                    .power_w_per_m
            };
            let with_mirror = integrate([f, b], paired_with_mirror);
            let own = integrate([f, f], unconjugated);
            let self_mirror = integrate([f, f], paired_with_mirror);
            assert!((flux - merged).norm() < 1e-8, "{flux}");
            assert!(
                (flux + 4.0 * with_mirror).norm() < 1e-8,
                "{flux} {with_mirror}"
            );
            // ⟨f, f⟩ is the signed power; ⟨f, M f⟩ = −R(f, f)/4 = 0.
            assert!((own - 1.0).norm() < 1e-8, "{own}");
            assert!(self_mirror.norm() < 1e-8, "{self_mirror}");
            eprintln!(
                "{polarisation:?} β/k0 {:.6}: R(f, b) = {flux:.10}, −4⟨f, Mb⟩ = {:.10}, ⟨f, f⟩ = {own:.10}",
                f.physical_coordinate().re / K,
                -4.0 * with_mirror
            );
        }
    }
}

#[test]
fn inverse_square_root_orthonormalises_and_refuses_singular_grams() {
    let c = Complex::new;
    let gram = DMatrix::from_row_slice(
        3,
        3,
        &[
            c(1.0, 0.0),
            c(0.02, -0.01),
            c(-0.03, 0.005),
            c(0.02, -0.01),
            c(1.0, 0.0),
            c(0.01, 0.04),
            c(-0.03, 0.005),
            c(0.01, 0.04),
            c(1.0, 0.0),
        ],
    );
    let root = inverse_sqrt(&gram, 1e-8).unwrap();
    let identity = root.transpose() * &gram * &root;
    let defect = (identity - DMatrix::identity(3, 3)).norm();
    assert!(defect < 1e-14, "{defect:e}");
    assert_eq!(
        inverse_sqrt(&DMatrix::identity(2, 2), 1e-8).unwrap(),
        DMatrix::identity(2, 2)
    );
    let singular = DMatrix::from_element(2, 2, Complex::ONE);
    assert!(inverse_sqrt(&singular, 1e-8).is_none());
}

fn complex_tensor_fixture(loss: f64) -> ModeStack {
    use lamina_core::{AnalyticalMaterialHandle, AnalyticalTensorMaterialHandle, Rotation};
    use lamina_materials::ConstantTensor;
    let principal = [2.138_f64.powi(2), 2.211_f64.powi(2), 2.211_f64.powi(2)];
    let epsilon = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                Complex::new(principal[i], loss)
            } else {
                Complex::ZERO
            }
        })
    });
    let mu = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { Complex::ONE } else { Complex::ZERO })
    });
    let (s, c) = 30_f64.to_radians().sin_cos();
    let film = Region::oriented(
        AnalyticalTensorMaterialHandle::new(ConstantTensor::new(epsilon, mu).unwrap()),
        Rotation::from_matrix([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).unwrap(),
    );
    let clad = AnalyticalMaterialHandle::new(Constant::dielectric(1.444_f64.powi(2)));
    Stack::builder(clad.clone().into(), clad.into())
        .layer(film, Length::micrometres(0.3))
        .finalise()
}
fn complex_tensor_request(stack: &ModeStack) -> ModalBasisRequest {
    let wavelength = Length::micrometres(1.55);
    let k0 = TAU / wavelength.as_centimetres();
    let covering = ModalWindow::covering(
        stack.clone(),
        wavelength,
        [1.444 * k0 * (1. + 1e-4), 2.211 * k0],
        [-0.05 * k0, 0.05 * k0],
        [Some(ExteriorSheet::Proper); 2],
    )
    .unwrap();
    ModalBasisRequest::new(wavelength, ModeFamily::All, covering.window)
}
#[test]
fn complex_coupled_window_retains_lossy_modes_and_fields() {
    for loss in [0., 0.001] {
        let stack = complex_tensor_fixture(loss);
        let request = complex_tensor_request(&stack);
        let basis = coupled_modal_basis_in_window_with(&Scatter4::new(), stack, request).unwrap();
        assert_eq!(basis.expected, Some(2), "{:?}", basis.unresolved);
        assert_eq!(basis.modes.len(), 2, "{:?}", basis.unresolved);
        assert_eq!(
            basis.status,
            BasisStatus::Complete,
            "{:?}",
            basis.unresolved
        );
        for mode in &basis.modes {
            assert_eq!(mode.point.provenance().channel(), Channel::Coupled);
            let unavailable = mode
                .point
                .normalize_with(
                    Scatter2::new(),
                    PoleVariable::BetaAtFixedK0,
                    request.assumption,
                    PoleNormalizationSettings::default(),
                    request.recovery,
                )
                .expect_err("physical coupled pole normalisation is unavailable");
            assert!(matches!(
                unavailable.cause,
                NormalizationError::CoupledChannel
            ));
            if loss > 0. {
                assert!(mode.point.physical_coordinate().im > 0.);
            }
            let sampling = FieldSampling::new().layer(0, lamina_core::LayerSampling::uniform(11));
            let fields = mode
                .coupled_fields_with(Scatter4::new(), &sampling, request.recovery)
                .unwrap();
            assert!(!fields.is_empty());
            assert!(
                fields
                    .iter()
                    .flatten()
                    .all(|v| v.re.is_finite() && v.im.is_finite())
            );
        }
    }
}

#[test]
fn coupled_postprocessing_failure_preserves_accepted_points() {
    let stack = complex_tensor_fixture(0.001);
    let mut request = complex_tensor_request(&stack);
    request.recovery.characteristic_limit = 0.;
    let error = coupled_modal_basis_in_window_with(&Scatter4::new(), stack, request).unwrap_err();
    let ModalBasisError::Postprocessing(report) = error else {
        panic!("{error:?}")
    };
    assert_eq!(report.expected, Some(2));
    assert_eq!(report.accepted.len(), 2);
    assert!(report.discovery_complete());
    assert!(matches!(*report.cause, ModalBasisError::Fields { .. }));
    let sampling = FieldSampling::new().layer(0, lamina_core::LayerSampling::uniform(5));
    for point in &report.accepted {
        let original = point.physical_coordinate();
        let recovered = point
            .recover_coupled_fields_with(
                Scatter4::new(),
                &sampling,
                FieldRecoverySettings::default(),
            )
            .unwrap();
        assert_eq!(recovered.point.physical_coordinate(), original);
        assert!(recovered.relative_boundary_defect < 1e-8);
    }
}

#[test]
fn coupled_window_crossing_internal_direction_groups_counts_physical_roots() {
    use lamina_core::{AnalyticalMaterialHandle, AnalyticalTensorMaterialHandle, Rotation};
    use lamina_materials::ConstantTensor;
    let e = [
        [
            Complex::new(4.614924423532965, 0.001),
            Complex::new(-0.2103677462019742, 0.),
            Complex::ZERO,
        ],
        [
            Complex::new(-0.2103677462019742, 0.),
            Complex::new(4.8850755764670355, 0.001),
            Complex::ZERO,
        ],
        [Complex::ZERO, Complex::ZERO, Complex::new(5., 0.001)],
    ];
    let mu = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { Complex::ONE } else { Complex::ZERO })
    });
    let film = Region::oriented(
        AnalyticalTensorMaterialHandle::new(ConstantTensor::new(e, mu).unwrap()),
        Rotation::identity(),
    );
    let clad = AnalyticalMaterialHandle::new(Constant::dielectric(2.));
    let stack: ModeStack = Stack::builder(clad.clone().into(), clad.into())
        .layer(film, Length::centimetres(3e-7 / 0.01))
        .finalise();
    let window = ModalWindow::Chart {
        re: [-2.8016994604858483, 0.590874861106552],
        im: [-0.8083647645890257, 0.8083647645890257],
    };
    let request =
        ModalBasisRequest::new(Length::centimetres(1.5e-6 / 0.01), ModeFamily::All, window);
    let k = request.k0_cm();
    let basis = coupled_modal_basis_in_window_with(&Scatter4::new(), stack, request).unwrap();
    // Independent Maxwell winding is 2 at four contour refinements.
    assert_eq!(basis.expected, Some(2));
    assert_eq!(basis.found(), 2);
    assert_eq!(basis.status, BasisStatus::Complete);
    assert!(basis.unresolved.is_empty());
    for (mode, expected) in basis.modes.iter().zip([
        Complex::new(1.8406057095780013, 0.00019080478610739515),
        Complex::new(1.6391827512627015, 0.00009794220868028821),
    ]) {
        assert!((mode.point.physical_coordinate() / k - expected).norm() < 1e-8);
        let sampling = FieldSampling::new().layer(0, lamina_core::LayerSampling::uniform(11));
        let fields = mode
            .coupled_fields_with(Scatter4::new(), &sampling, request.recovery)
            .unwrap();
        assert!(
            fields
                .iter()
                .flatten()
                .all(|v| v.re.is_finite() && v.im.is_finite())
        );
    }
}

#[test]
fn coupled_isotropic_reduction_matches_scalar_union() {
    let stack: ModeStack = Stack::from_analytical_materials(
        Constant::dielectric(1.444_f64.powi(2)),
        Constant::dielectric(1.444_f64.powi(2)),
    )
    .analytical_layer(Constant::dielectric(4.8), Length::micrometres(0.3))
    .finalise()
    .into();
    let request = complex_tensor_request(&stack);
    let coupled =
        coupled_modal_basis_in_window_with(&Scatter4::new(), stack.clone(), request).unwrap();
    assert_eq!(coupled.status, BasisStatus::Complete);
    let mut scalar = Vec::new();
    for polarisation in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        let mut scalar_request = request;
        scalar_request.family = ModeFamily::Polarised(polarisation);
        let basis =
            modal_basis_in_window_with(&Scatter2::new(), stack.clone(), scalar_request).unwrap();
        assert_eq!(basis.status, BasisStatus::Complete);
        scalar.extend(basis.modes.iter().map(|m| m.point.physical_coordinate()));
    }
    assert_eq!(coupled.found(), scalar.len());
    for mode in &coupled.modes {
        let beta = mode.point.physical_coordinate();
        assert!(
            scalar
                .iter()
                .any(|b| (*b - beta).norm() / beta.norm() < 1e-8)
        );
    }
}

#[test]
fn coupled_basis_rejects_active_layers_and_closed_stacks() {
    let active = complex_tensor_fixture(-0.001);
    let request = complex_tensor_request(&active);
    assert!(matches!(
        coupled_modal_basis_in_window_with(&Scatter4::new(), active, request),
        Err(ModalBasisError::CoupledSupport { .. })
    ));
    assert!(matches!(
        coupled_modal_basis_in_window_with(
            &Scatter4::new(),
            walled(WallKind::PerfectElectric),
            request
        ),
        Err(ModalBasisError::CoupledSupport { .. })
    ));
}
