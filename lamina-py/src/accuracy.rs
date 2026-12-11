//! SI packing of the existing mode-layer coordinate assessment.
use crate::records as rec;
use crate::solve::{M_PER_CM, c2};
use lamina_mode::core::{ModalDerivativeBackend, Scatter2, Scatter4, Transfer2, Transfer4};
use lamina_mode::{
    BetaAccuracyError, BetaAccuracySettings, ComponentResolution, LocalAnalyticityAssumption,
    ModePoint,
};

pub fn record(
    point: &ModePoint,
    input_hash: &str,
    assumption: &str,
    index: usize,
    relative: f64,
    absolute_per_m: f64,
) -> Result<rec::BetaAccuracy, BetaAccuracyError> {
    if !absolute_per_m.is_finite() || absolute_per_m < 0.0 {
        return Err(BetaAccuracyError::InvalidSettings);
    }
    let settings = BetaAccuracySettings {
        relative_tolerance: relative,
        absolute_tolerance_per_cm: absolute_per_m * M_PER_CM,
    };
    fn assess<B: ModalDerivativeBackend>(
        point: &ModePoint,
        backend: B,
        settings: BetaAccuracySettings,
    ) -> Result<lamina_mode::BetaAccuracyReport, BetaAccuracyError> {
        point.beta_accuracy_with(
            backend,
            LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness,
            settings,
        )
    }
    // The physical partial must use the retained source gauge, including a
    // Transfer4 count fallback. Requested family alone is insufficient.
    let report = if point.backend() == std::any::type_name::<Scatter2>() {
        assess(point, Scatter2::new(), settings)
    } else if point.backend() == std::any::type_name::<Transfer2>() {
        assess(point, Transfer2::new(), settings)
    } else if point.backend() == std::any::type_name::<Scatter4>() {
        assess(point, Scatter4::new(), settings)
    } else if point.backend() == std::any::type_name::<Transfer4>() {
        assess(point, Transfer4::new(), settings)
    } else {
        return Err(BetaAccuracyError::BackendMismatch {
            source_backend: point.backend(),
            evaluation_backend: "unregistered Python backend",
        });
    }?;
    let component = |c: lamina_mode::ComponentAccuracy| rec::AccuracyComponent {
        value_rad_per_m: c.value_per_cm / M_PER_CM,
        absolute_error_indicator_rad_per_m: c.absolute_error_indicator_per_cm / M_PER_CM,
        relative_error_indicator: c.relative_error_indicator,
        requested_tolerance_rad_per_m: c.requested_tolerance_per_cm / M_PER_CM,
        status: match c.resolution {
            ComponentResolution::EstimatedResolved => "estimated_resolved",
            ComponentResolution::Unresolved => "unresolved",
        }
        .into(),
    };
    let physical = &report.physical_evidence;
    let derivative = physical.outcomes[0]
        .result
        .as_ref()
        .map_err(|e| BetaAccuracyError::Derivative(e.clone()))?
        .value;
    let value = *physical
        .characteristic
        .as_ref()
        .map_err(|e| BetaAccuracyError::Characteristic(e.clone()))?;
    let record = rec::BetaAccuracy {
        schema: rec::BETA_ACCURACY_SCHEMA.into(),
        schema_version: 1,
        conventions: rec::Conventions::current(),
        assumption: assumption.into(),
        input_hash: input_hash.into(),
        mode_index: index,
        source_backend: point.backend().into(),
        relative_tolerance: relative,
        absolute_tolerance_rad_per_m: absolute_per_m,
        real: component(report.real),
        imaginary: component(report.imaginary),
        evidence: rec::BetaAccuracyEvidence {
            native_coordinate: c2(report.native_evidence.native_coordinate),
            native_characteristic: c2(report.native_evidence.value),
            native_derivative: c2(report.native_evidence.derivative),
            native_residual_floor: report
                .native_evidence
                .residual_floor
                .ok_or(BetaAccuracyError::MissingFloorEvidence)?,
            physical_characteristic: c2(value),
            physical_beta_derivative_per_rad_per_m: c2(derivative * M_PER_CM),
            physical_newton_correction_rad_per_m: c2(
                report.physical_newton_correction_per_cm / M_PER_CM
            ),
            mapped_roundoff_indicator_rad_per_m: report.mapped_roundoff_indicator_per_cm / M_PER_CM,
            indicator_is_bound: false,
        },
    };
    rec::check_identity(&record).map_err(|_| BetaAccuracyError::NonFiniteEvidence)?;
    Ok(record)
}
