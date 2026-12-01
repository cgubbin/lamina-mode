//! Region-resolved closed-form field integrals of two unit-power modes of one
//! enumerated basis.
use crate::records::{self as rec, FieldFormSpec};
use crate::solve::{Failure, Solved, assumption, c2, point, recovery_settings};
use lamina_mode::core::{ExteriorSampling, FieldSampling, Scatter2, Scatter4};
use lamina_mode::units::Length;
use lamina_mode::{Complex, FieldForm, FieldIntegralError, FormWeight, ProfileNormalization};

fn form(index: usize, spec: &FieldFormSpec) -> Result<FieldForm, Failure> {
    Ok(match spec {
        FieldFormSpec::PowerFlux => FieldForm::PowerFlux,
        FieldFormSpec::Cross => FieldForm::Cross,
        FieldFormSpec::ElectricEnergy => FieldForm::ElectricEnergy,
        FieldFormSpec::MagneticEnergy => FieldForm::MagneticEnergy,
        FieldFormSpec::Custom { weight, conjugate } => {
            if weight.len() != 6 || weight.iter().any(|row| row.len() != 6) {
                return Err(Failure::Invalid(format!(
                    "form {index}: weight must be 6 x 6"
                )));
            }
            let weight: FormWeight = std::array::from_fn(|r| {
                std::array::from_fn(|c| Complex::new(weight[r][c][0], weight[r][c][1]))
            });
            FieldForm::Custom {
                weight: Box::new(weight),
                conjugate: *conjugate,
            }
        }
    })
}

/// The seed amplitude that gives mode `index` its unit-power profile.
fn unit_power_amplitude(solved: &Solved, index: usize) -> Result<Complex, Failure> {
    let mode = point(solved, index)?;
    let at = FieldSampling::new().left_exterior(ExteriorSampling::point(Length::zero()));
    if solved.coupled() {
        let profile = mode
            .hybrid_power_profile_with(&Scatter4::new(), &at)
            .map_err(|e| Failure::Fields(format!("{e}: {e:?}")))?;
        return Ok(profile.scale);
    }
    let settings = recovery_settings(&solved.record.input.request);
    let profile = mode
        .guided_power_profile_with(Scatter2::new(), &at, settings)
        .map_err(|e| Failure::Fields(format!("{e}: {e:?}")))?;
    match profile.normalization {
        ProfileNormalization::GuidedPower(n) => Ok(settings.amplitude * n.scale),
        _ => Err(Failure::Fields("profile is not power normalised".into())),
    }
}

pub fn field_integrals(
    solved: &Solved,
    first: usize,
    second: usize,
    forms_json: &str,
) -> Result<rec::FieldIntegrals, Failure> {
    let specs: Vec<FieldFormSpec> =
        serde_json::from_str(forms_json).map_err(|e| Failure::Invalid(format!("forms: {e}")))?;
    if specs.is_empty() {
        return Err(Failure::Invalid("at least one form is required".into()));
    }
    let forms = specs
        .iter()
        .enumerate()
        .map(|(i, s)| form(i, s))
        .collect::<Result<Vec<_>, _>>()?;
    let (a, b) = (point(solved, first)?, point(solved, second)?);
    let amplitudes = [
        unit_power_amplitude(solved, first)?,
        unit_power_amplitude(solved, second)?,
    ];
    let result = if solved.coupled() {
        a.field_integrals_with(b, &Scatter4::new(), amplitudes, &forms)
    } else {
        a.field_integrals_with(b, &Scatter2::new(), amplitudes, &forms)
    };
    let result = result.map_err(|e| match e {
        FieldIntegralError::InvalidWeight { .. } => Failure::Invalid(e.to_string()),
        FieldIntegralError::Pml(_) => Failure::Unsupported(e.to_string()),
        other => Failure::Integration(format!("{other}: {other:?}")),
    })?;
    Ok(rec::FieldIntegrals {
        schema: rec::FIELD_INTEGRALS_SCHEMA.to_owned(),
        schema_version: rec::SCHEMA_VERSION,
        conventions: rec::Conventions::current(),
        assumption: assumption(&solved.record.input.stack).to_owned(),
        input_hash: solved.record.input_hash.clone(),
        first_mode_index: first,
        second_mode_index: second,
        forms: specs,
        values: result
            .values
            .iter()
            .map(|regions| regions.iter().copied().map(c2).collect())
            .collect(),
        boundaries_m: result.boundaries_m.iter().map(|z| z + 0.).collect(),
    })
}
