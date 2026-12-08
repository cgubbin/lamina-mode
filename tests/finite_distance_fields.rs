#[path = "support/leaky_reference.rs"]
mod reference;
use lamina_core::{
    Constant, ExteriorSampling, FieldSampling, LayerSampling, Polarisation, Scatter2, Stack,
};
use lamina_mode::*;
use lamina_units::Length;
fn stack() -> ModeStack {
    Stack::from_analytical_materials(
        Constant::dielectric(3.476_f64.powi(2)),
        Constant::dielectric(1.444_f64.powi(2)),
    )
    .analytical_layer(
        Constant::dielectric(1.444_f64.powi(2)),
        Length::centimetres(0.000149),
    )
    .analytical_layer(
        Constant::dielectric(3.476_f64.powi(2)),
        Length::centimetres(0.000022),
    )
    .finalise()
    .into()
}
fn sampling() -> FieldSampling<f64> {
    FieldSampling::new()
        .left_exterior(ExteriorSampling::distances([
            Length::centimetres(0.00005),
            Length::zero(),
        ]))
        .layer(
            0,
            LayerSampling::offsets(
                [0., 0.25, 0.5, 0.75, 1.].map(|f| Length::centimetres(f * 0.000149)),
            ),
        )
        .layer(
            1,
            LayerSampling::offsets(
                [0., 0.25, 0.5, 0.75, 1.].map(|f| Length::centimetres(f * 0.000022)),
            ),
        )
        .right_exterior(ExteriorSampling::distances([
            Length::zero(),
            Length::centimetres(0.00005),
        ]))
}
fn rows(f: &lamina_core::OwnedModeFields) -> Vec<[Complex; 6]> {
    let e = f.quantity().electric();
    let h = f.quantity().magnetic();
    (0..f.sampling().len())
        .map(|i| [e.x()[i], e.y()[i], e.z()[i], h.x()[i], h.y()[i], h.z()[i]])
        .collect()
}
#[test]
fn public_soi_six_cases_preserve_strict_failures_and_qualify_finite_fields() {
    let mut strict_failures = 0;
    for case in reference::CASES {
        let pol = if case.te {
            Polarisation::TransverseElectric
        } else {
            Polarisation::TransverseMagnetic
        };
        let mut request = ModalBasisRequest::new(
            Length::micrometres(1.55 / case.factor),
            pol.into(),
            ModalWindow::Chart {
                re: case.re,
                im: case.im,
            },
        );
        if modal_basis_in_window_with(&Scatter2::new(), stack(), request).is_err() {
            strict_failures += 1;
        }
        request.recovery.policy = FieldRecoveryPolicy::FiniteDistance;
        let basis = modal_basis_in_window_with(&Scatter2::new(), stack(), request).unwrap();
        assert_eq!(basis.found(), 1);
        assert_eq!(basis.expected, Some(1));
        let point = &basis.modes[0].point;
        let sig = point.signature().unwrap();
        let before = point.physical_coordinate();
        let fields = point
            .recover_fields_with(Scatter2::new(), &sampling(), request.recovery)
            .unwrap();
        assert_eq!(point.physical_coordinate(), before);
        assert!(
            matches!(fields.qualification, FieldQualification::FiniteDistance{relative_matching_defect,..} if relative_matching_defect<1e-8)
        );
        let got = rows(&fields.fields);
        let gauge = got[12][if case.te { 1 } else { 4 }];
        let scale = case
            .fields
            .iter()
            .flatten()
            .map(|z| Complex::new(z[0], z[1]).norm())
            .fold(0., f64::max);
        let error = got
            .iter()
            .zip(case.fields)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(a, b)| (*a / gauge - Complex::new(b[0], b[1])).norm() / scale)
            .fold(0., f64::max);
        assert!(
            error < 1e-8,
            "TE={} factor={} independent field error={error}",
            case.te,
            case.factor
        );
        // Independently check all interface tangential traces, not the matching fit alone.
        let total = got.iter().flatten().map(|z| z.norm()).fold(0., f64::max);
        for (a, b) in [(1, 2), (6, 7), (11, 12)] {
            for c in [0, 1, 3, 4] {
                assert!((got[a][c] - got[b][c]).norm() / total < 1e-8);
            }
        }
        // Outgoing conditions are measured relative to each exterior's own amplitude.
        for (i, k, eps, sign) in [
            (1, sig.left.unwrap(), 3.476_f64.powi(2), -1.),
            (12, sig.right.unwrap(), 1.444_f64.powi(2), 1.),
        ] {
            let (phi, w, p) = if case.te {
                (got[i][1], -Complex::i() * got[i][3], 1.)
            } else {
                (got[i][4], Complex::i() * got[i][0], eps)
            };
            let expected = Complex::i() * sign * k / (p * sig.k0) * phi;
            assert!((w - expected).norm() / (w.norm() + expected.norm()) < 1e-8);
        }
        // TM fixtures have a conditioned transfer representation; compare
        // another existing backend without treating thick TE transfer as an oracle.
        if !case.te {
            let transfer = point
                .recover_fields_with(lamina_core::Transfer2::new(), &sampling(), request.recovery)
                .unwrap();
            let t = rows(&transfer.fields);
            let tg = t[12][4];
            let difference = got
                .iter()
                .zip(&t)
                .flat_map(|(a, b)| a.iter().zip(b))
                .map(|(a, b)| (*a / gauge - *b / tg).norm() / scale)
                .fold(0., f64::max);
            assert!(
                difference < 1e-8,
                "conditioned Transfer2/Scatter2 mismatch {difference}"
            );
        }
        let amp = Complex::new(0.7, -0.3);
        let scaled = point
            .recover_fields_with(
                Scatter2::new(),
                &sampling(),
                FieldRecoverySettings {
                    amplitude: amp,
                    ..request.recovery
                },
            )
            .unwrap();
        for (a, b) in got.iter().zip(rows(&scaled.fields)) {
            for c in 0..6 {
                assert!((amp * a[c] - b[c]).norm() < 1e-12 * total);
            }
        }
        eprintln!(
            "TE={} factor={} independent_relative_field_error={error:.3e}",
            case.te, case.factor
        );
    }
    assert_eq!(strict_failures, 5);
}

#[test]
fn splitting_a_physical_layer_does_not_change_the_conditioned_fields() {
    let case = &reference::CASES[1];
    let stack: ModeStack = Stack::from_analytical_materials(
        Constant::dielectric(3.476_f64.powi(2)),
        Constant::dielectric(1.444_f64.powi(2)),
    )
    .analytical_layer(
        Constant::dielectric(1.444_f64.powi(2)),
        Length::centimetres(0.000149 / 2.),
    )
    .analytical_layer(
        Constant::dielectric(1.444_f64.powi(2)),
        Length::centimetres(0.000149 / 2.),
    )
    .analytical_layer(
        Constant::dielectric(3.476_f64.powi(2)),
        Length::centimetres(0.000022),
    )
    .finalise()
    .into();
    let mut request = ModalBasisRequest::new(
        Length::micrometres(1.55),
        Polarisation::TransverseElectric.into(),
        ModalWindow::Chart {
            re: case.re,
            im: case.im,
        },
    );
    request.recovery.policy = FieldRecoveryPolicy::FiniteDistance;
    let basis = modal_basis_in_window_with(&Scatter2::new(), stack, request).unwrap();
    let sampling = FieldSampling::new()
        .layer(0, LayerSampling::point(Length::centimetres(0.000149 / 4.)))
        .layer(2, LayerSampling::point(Length::centimetres(0.000022 / 2.)))
        .right_exterior(ExteriorSampling::point(Length::zero()));
    let f = basis.modes[0]
        .point
        .recover_fields_with(Scatter2::new(), &sampling, request.recovery)
        .unwrap();
    let values = rows(&f.fields);
    let gauge = values[2][1];
    for (row, reference_index) in values.iter().zip([3, 9, 12]) {
        for (value, reference) in row.iter().zip(case.fields[reference_index]) {
            assert!((*value / gauge - Complex::new(reference[0], reference[1])).norm() < 1e-10);
        }
    }
    // Matching choice and gauge are independent of the user's sample list.
    let other = basis.modes[0]
        .point
        .recover_fields_with(
            Scatter2::new(),
            &FieldSampling::new()
                .layer(2, LayerSampling::point(Length::centimetres(0.000022 / 2.))),
            request.recovery,
        )
        .unwrap();
    let other = rows(&other.fields);
    for c in 0..6 {
        assert!((values[1][c] - other[0][c]).norm() < 1e-12 * values[2][1].norm());
    }
}
