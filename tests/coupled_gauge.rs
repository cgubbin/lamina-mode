//! A Hermitian positive-definite exterior with a collapsed characteristic
//! reference basis on a regular, decaying sheet.

use lamina_core::{
    AnalyticalMaterialHandle, AnalyticalTensorMaterialHandle, CanonicalCoordinates, Channel,
    ComplexPlaneEvaluator, Constant, ConstitutiveError, ExteriorBranch, ExteriorWavevectors,
    ModeJet1, Rotation, Scatter4, SeedJet, Stack, StackRegion, Transfer4,
};
use lamina_materials::ConstantTensor;
use lamina_mode::{
    AnalyticAssumption, Complex, EnumerationError, GuidedDirection, GuidedWindow, ModeFamily,
    ModeStack, Region, enumerate_guided_modes_with,
};
use lamina_units::Length;
use nalgebra::{Matrix4, Vector4};
use ndarray::{Ix0, arr0};
use std::f64::consts::TAU;

type Jet = ModeJet1<Complex, Ix0>;

fn interface() -> ModeStack {
    // Eigenvalues are 2 and (3 ± sqrt(5))/2. Both constitutive tensors are
    // real symmetric positive definite. Keep their off-diagonal xy coupling.
    let tensor =
        [[1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 2.0]].map(|row| row.map(Complex::from));
    let material = ConstantTensor::new(tensor, tensor).unwrap();
    let right = Region::oriented(
        AnalyticalTensorMaterialHandle::new(material),
        Rotation::identity(),
    );
    let vacuum: Region = AnalyticalMaterialHandle::new(Constant::dielectric(1.0)).into();
    Stack::builder(vacuum, right).finalise()
}

fn outgoing_normals(beta: Complex) -> [Complex; 2] {
    // k0 = 1. The vacuum relation is standard. In the right medium,
    // H = ±i E reduces Maxwell to det([k]× ∓ i ε) = 0. Both
    // helicities give n² = 1 − β²/2, with no directional collision at β = 2.
    [
        Complex::I * (beta * beta - 1.0).sqrt(),
        Complex::I * (beta * beta / 2.0 - 1.0).sqrt(),
    ]
}

fn physical_matching_determinant(beta: Complex) -> Complex {
    let [left, right] = outgoing_normals(beta);
    let z = Complex::ZERO;
    let o = Complex::ONE;
    let left_te = Vector4::new(z, z, o, -left);
    let left_tm = Vector4::new(-left, o, z, z);
    let right_helix = |h: Complex| {
        // Ey = 1. The first row of [k]× − h ε determines Ex.  Hz
        // and Ez have no entry in the tangential matching conditions.
        let ex = -(right + h) / h;
        Vector4::new(ex, h, o, -h * ex)
    };
    Matrix4::from_columns(&[
        left_te,
        left_tm,
        right_helix(Complex::I),
        right_helix(-Complex::I),
    ])
    .determinant()
}

#[test]
fn fixed_exterior_columns_create_a_false_zero_and_guided_count_refuses_it() {
    let stack = interface();
    let centre = Complex::from(2.0);
    let transfer = ComplexPlaneEvaluator::<Jet, _, _>::compile(&stack, Transfer4::new()).unwrap();
    let scatter = ComplexPlaneEvaluator::<Jet, _, _>::compile(&stack, Scatter4::new()).unwrap();

    let sample = |beta| {
        let coords =
            CanonicalCoordinates::new(Jet::constant(arr0(Complex::ONE)), Jet::constant(arr0(beta)));
        let [left, right] = outgoing_normals(beta).map(|n| {
            let jet = Jet::constant(arr0(n));
            ExteriorBranch::Pair([jet.clone(), jet])
        });
        let exterior = ExteriorWavevectors::from_branches(Some(left), Some(right));
        [
            physical_matching_determinant(beta),
            transfer
                .checked_determinant(&coords, &exterior, Channel::Coupled)
                .unwrap()
                .value()
                .value()[()],
            scatter
                .checked_determinant(&coords, &exterior, Channel::Coupled)
                .unwrap()
                .value()
                .value()[()],
        ]
    };
    let at_centre = sample(centre);
    assert!(at_centre[0].norm() > 1.0, "{at_centre:?}");
    assert!(
        at_centre[1..].iter().all(|d| d.norm() < 1e-12),
        "{at_centre:?}"
    );

    for radius in [1e-2, 1e-3] {
        let mut previous = sample(centre + radius);
        let mut phases = [0.0_f64; 3];
        for step in 1..=128 {
            let beta = centre + Complex::from_polar(radius, TAU * f64::from(step) / 128.0);
            let next = sample(beta);
            for (phase, (a, b)) in phases.iter_mut().zip(previous.into_iter().zip(next)) {
                let increment = (b / a).arg();
                assert!(increment.abs() < 0.2);
                *phase += increment;
            }
            previous = next;
        }
        assert!(phases[0].abs() < 1e-10, "{phases:?}");
        assert!(
            phases[1..]
                .iter()
                .all(|phase| (phase / TAU - 1.0).abs() < 1e-10),
            "{phases:?}"
        );
    }

    let request = |abs_beta| GuidedWindow {
        wavelength: Length::centimetres(TAU),
        family: ModeFamily::All,
        direction: GuidedDirection::Forward,
        abs_beta,
        cutoff_margin: 1e-3,
        phase_tolerance: 1e-11,
        max_subdivisions: 1000,
        refinement: Default::default(),
        assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
    };
    // The first window samples the gauge zero at its midpoint. The shifted
    // window misses it in the preflight samples but localises the same zero.
    for window in [[1.99, 2.01], [1.9899, 2.0099]] {
        let reports = [
            enumerate_guided_modes_with(Scatter4::new(), stack.clone(), request(window)),
            enumerate_guided_modes_with(Transfer4::new(), stack.clone(), request(window)),
        ];
        for report in reports {
            assert!(matches!(
                report,
                Err(EnumerationError::Constitutive(
                    ConstitutiveError::Unsupported {
                        region: StackRegion::RightExterior,
                        ..
                    }
                ))
            ));
        }
    }
    let nearby = enumerate_guided_modes_with(Scatter4::new(), stack, request([2.01, 2.02]));
    assert!(matches!(
        nearby,
        Err(EnumerationError::Constitutive(
            ConstitutiveError::Unsupported {
                region: StackRegion::RightExterior,
                ..
            }
        ))
    ));
}
