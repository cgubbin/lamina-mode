//! `mode-field-integrals`: closed-form region integrals against independent
//! dense quadrature of sampled fields.
use lamina_mode::core::{ExteriorSampling, LayerSampling};
use lamina_mode::prelude::*;
use lamina_mode::units::LengthUnit;
use lamina_mode::{
    FieldForm, FieldIntegralError, FieldRecoverySettings, FormWeight as Weight, ModePoint,
};

const WAVELENGTH_CM: f64 = 1.0;
/// Left exterior, two layers, right exterior.
const EPS: [f64; 4] = [1.0, 4.0, 3.0, 2.1];
const THICKNESS_CM: [f64; 2] = [0.5, 0.3];

fn modes(pol: Polarisation) -> Vec<ModePoint> {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::dielectric(EPS[3]))
        .analytical_layer(
            Constant::dielectric(EPS[1]),
            Length::centimetres(THICKNESS_CM[0]),
        )
        .analytical_layer(
            Constant::dielectric(EPS[2]),
            Length::centimetres(THICKNESS_CM[1]),
        )
        .finalise();
    let basis = enumerate_guided_modes(
        stack,
        GuidedWindow::new(Length::centimetres(WAVELENGTH_CM), pol),
    )
    .expect("enumeration");
    assert!(basis.is_complete());
    assert!(basis.modes.len() >= 2, "want a multimode stack");
    basis.modes
}

/// |E|² weight: identity on the electric block.
fn electric_norm() -> Weight {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if r == c && r < 3 {
                Complex::ONE
            } else {
                Complex::ZERO
            }
        })
    })
}

fn simpson(values: &[f64], width: f64) -> f64 {
    let n = values.len() - 1;
    assert!(n.is_multiple_of(2));
    let h = width / n as f64;
    let inner: f64 = values[1..n]
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 0 { 4. * v } else { 2. * v })
        .sum();
    h / 3. * (values[0] + inner + values[n])
}

/// ∫ |E|² dz over one region in V²/m, by Simpson on `n` + 1 samples.
fn quadrature(point: &ModePoint, region: usize, n: usize) -> f64 {
    let beta = point.physical_coordinate().re;
    let k0 = std::f64::consts::TAU / WAVELENGTH_CM;
    let (sampling, width_cm) = match region {
        0 | 3 => {
            let decay = (beta * beta - EPS[region] * k0 * k0).sqrt();
            let width = 40. / decay;
            let distances = (0..=n).map(|i| width * i as f64 / n as f64);
            let ext = ExteriorSampling::distances_in(distances, LengthUnit::Centimetre);
            let s = FieldSampling::new();
            (
                if region == 0 {
                    s.left_exterior(ext)
                } else {
                    s.right_exterior(ext)
                },
                width,
            )
        }
        layer => (
            FieldSampling::new().layer(
                layer - 1,
                LayerSampling::uniform_with_boundaries(n + 1, true, true),
            ),
            THICKNESS_CM[layer - 1],
        ),
    };
    let fields = point
        .recover_fields_with(Scatter2::new(), &sampling, FieldRecoverySettings::default())
        .expect("field recovery");
    let e = fields.fields.quantity().electric();
    let density: Vec<f64> = (0..=n)
        .map(|i| e.x()[i].norm_sqr() + e.y()[i].norm_sqr() + e.z()[i].norm_sqr())
        .collect();
    assert_eq!(density.len(), n + 1);
    simpson(&density, width_cm) * 0.01
}

#[test]
fn region_integrals_match_dense_quadrature() {
    for pol in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        for point in &modes(pol) {
            let integrals = point
                .field_integrals_with(
                    point,
                    &Scatter2::new(),
                    [Complex::ONE; 2],
                    &[FieldForm::Custom {
                        weight: Box::new(electric_norm()),
                        conjugate: true,
                    }],
                )
                .expect("integrals");
            assert_eq!(integrals.values[0].len(), 4);
            for (region, value) in integrals.values[0].iter().enumerate() {
                let reference = quadrature(point, region, 16000);
                let err = (value.re - reference).abs() / reference;
                assert!(
                    err < 1e-10,
                    "{pol:?} region {region}: {value} vs {reference} ({err:.1e})"
                );
                assert!(value.im.abs() < 1e-12 * value.re);
            }
        }
    }
}

#[test]
fn regions_sum_to_signed_power() {
    for pol in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        for point in &modes(pol) {
            let settings = FieldRecoverySettings::default();
            let profile = point
                .guided_power_profile_with(
                    Scatter2::new(),
                    &FieldSampling::new().layer_centres(),
                    settings,
                )
                .expect("unit-power profile");
            let lamina_mode::ProfileNormalization::GuidedPower(norm) = profile.normalization else {
                panic!("expected guided power normalisation");
            };
            let a = settings.amplitude * norm.scale;
            let integrals = point
                .field_integrals_with(point, &Scatter2::new(), [a, a], &[FieldForm::PowerFlux])
                .expect("integrals");
            let total: f64 = integrals.values[0].iter().map(|v| v.re).sum();
            assert!(
                (total - norm.signed_power_w_per_m).abs() < 1e-12,
                "{pol:?}: {total}"
            );
        }
    }
}

#[test]
fn custom_weight_reproduces_named_form() {
    let te = modes(Polarisation::TransverseElectric);
    let mut flux: Weight = [[Complex::ZERO; 6]; 6];
    flux[5][1] = Complex::ONE;
    flux[4][2] = -Complex::ONE;
    let forms = [
        FieldForm::PowerFlux,
        FieldForm::Custom {
            weight: Box::new(flux),
            conjugate: true,
        },
    ];
    let r = te[0]
        .field_integrals_with(&te[1], &Scatter2::new(), [Complex::ONE; 2], &forms)
        .expect("integrals");
    // PowerFlux is ½ · 0.01/Z₀ times the raw form; Custom is 0.01 times it.
    let z0 = 376.730313412;
    for (named, custom) in r.values[0].iter().zip(&r.values[1]) {
        assert!((named * 2. * z0 - custom).norm() <= 1e-12 * custom.norm().max(1e-300));
    }
    assert_eq!(r.boundaries_m.len(), 3);
    assert!((r.boundaries_m[2] - 0.008).abs() < 1e-15);
}

#[test]
fn non_finite_weight_is_refused() {
    let te = modes(Polarisation::TransverseElectric);
    let mut weight = electric_norm();
    weight[0][0] = Complex::new(f64::NAN, 0.);
    let r = te[0].field_integrals_with(
        &te[0],
        &Scatter2::new(),
        [Complex::ONE; 2],
        &[
            FieldForm::PowerFlux,
            FieldForm::Custom {
                weight: Box::new(weight),
                conjugate: true,
            },
        ],
    );
    assert!(matches!(
        r,
        Err(FieldIntegralError::InvalidWeight { index: 1 })
    ));
}

#[test]
fn energy_forms_give_the_group_index() {
    // Nondispersive and lossless: n_g = c (W_e + W_m) / P.
    const C: f64 = 299_792_458.0;
    for pol in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        for point in &modes(pol) {
            let forms = [
                FieldForm::ElectricEnergy,
                FieldForm::MagneticEnergy,
                FieldForm::PowerFlux,
            ];
            let r = point
                .field_integrals_with(point, &Scatter2::new(), [Complex::ONE; 2], &forms)
                .expect("integrals");
            let [we, wm, p] = [0, 1, 2].map(|f| r.values[f].iter().map(|v| v.re).sum::<f64>());
            let energy_estimate = C * (we + wm) / p;
            let n_g = point
                .guided_group_index_with(&Scatter2::new(), Default::default(), 1e-8)
                .expect("group index")
                .value;
            assert!(
                (energy_estimate - n_g).abs() < 1e-9 * n_g,
                "{pol:?}: {energy_estimate} vs {n_g}"
            );
        }
    }
}
