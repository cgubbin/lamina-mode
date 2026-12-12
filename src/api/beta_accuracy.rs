//! Empirical component accuracy at retained fixed-frequency beta roots.
//! This reports numerical indicators, not rigorous physical error bounds.
use super::*;
use lamina_core::ModalDerivativeBackend;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaAccuracySettings {
    pub relative_tolerance: f64,
    /// Absolute component tolerance in inverse centimetres.
    pub absolute_tolerance_per_cm: f64,
}
impl Default for BetaAccuracySettings {
    fn default() -> Self {
        Self {
            relative_tolerance: 0.01,
            absolute_tolerance_per_cm: 0.0,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentResolution {
    EstimatedResolved,
    Unresolved,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComponentAccuracy {
    pub value_per_cm: f64,
    pub absolute_error_indicator_per_cm: f64,
    /// None at an exactly zero component; this is never infinity or NaN.
    pub relative_error_indicator: Option<f64>,
    pub requested_tolerance_per_cm: f64,
    pub resolution: ComponentResolution,
}
impl ComponentAccuracy {
    pub fn require_value(&self) -> Result<f64, BetaAccuracyError> {
        if ![
            self.value_per_cm,
            self.absolute_error_indicator_per_cm,
            self.requested_tolerance_per_cm,
        ]
        .into_iter()
        .all(f64::is_finite)
            || self.absolute_error_indicator_per_cm < 0.0
            || self.requested_tolerance_per_cm < 0.0
        {
            return Err(BetaAccuracyError::NonFiniteEvidence);
        }
        if self.resolution == ComponentResolution::EstimatedResolved
            && self.absolute_error_indicator_per_cm <= self.requested_tolerance_per_cm
        {
            Ok(self.value_per_cm)
        } else {
            Err(BetaAccuracyError::UnresolvedComponent {
                value: self.value_per_cm,
                indicator: self.absolute_error_indicator_per_cm,
                tolerance: self.requested_tolerance_per_cm,
            })
        }
    }
}

#[derive(Clone, Debug)]
pub struct BetaAccuracyReport {
    pub point: ModePoint,
    pub real: ComponentAccuracy,
    pub imaginary: ComponentAccuracy,
    pub physical_newton_correction_per_cm: Complex,
    pub mapped_roundoff_indicator_per_cm: f64,
    pub settings: BetaAccuracySettings,
    pub native_evidence: NumericalEvidence,
    pub physical_evidence: LocalDerivativeReport,
}

#[derive(Debug, thiserror::Error)]
pub enum BetaAccuracyError {
    #[error("beta accuracy tolerances must be finite and nonnegative")]
    InvalidSettings,
    #[error("beta accuracy needs a fixed-frequency in-plane root")]
    UnsupportedCoordinate,
    #[error("accuracy needs retained backend {source_backend}, received {evaluation_backend}")]
    BackendMismatch {
        source_backend: &'static str,
        evaluation_backend: &'static str,
    },
    #[error("no derivative-confirmed native round-off floor is available")]
    MissingFloorEvidence,
    #[error("physical beta derivative request failed")]
    Request(#[source] Box<LocalDerivativeRequestFailure>),
    #[error("physical characteristic evaluation failed")]
    Characteristic(#[source] Diagnostic),
    #[error("physical beta derivative is unavailable")]
    Derivative(#[source] LocalDerivativeFailure),
    #[error("physical simple-root denominator is unresolved")]
    UnresolvedDerivative,
    #[error("fresh and retained characteristics are inconsistent in their gauge")]
    IncompatibleGauge,
    #[error("accuracy evidence is nonfinite or unrepresentable")]
    NonFiniteEvidence,
    #[error(
        "component {value} is unresolved: indicator {indicator} exceeds requested tolerance {tolerance} (cm^-1)"
    )]
    UnresolvedComponent {
        value: f64,
        indicator: f64,
        tolerance: f64,
    },
}

pub(super) fn component(
    value: f64,
    indicator: f64,
    settings: BetaAccuracySettings,
) -> Result<ComponentAccuracy, BetaAccuracyError> {
    let limit = settings.absolute_tolerance_per_cm + settings.relative_tolerance * value.abs();
    if !value.is_finite() || !indicator.is_finite() || indicator < 0.0 || !limit.is_finite() {
        return Err(BetaAccuracyError::NonFiniteEvidence);
    }
    let relative = if value == 0.0 {
        None
    } else {
        let relative = indicator / value.abs();
        // An overflowing ratio carries no finite relative estimate. The
        // absolute indicator and unresolved status remain available.
        relative.is_finite().then_some(relative)
    };
    Ok(ComponentAccuracy {
        value_per_cm: value,
        absolute_error_indicator_per_cm: indicator,
        relative_error_indicator: relative,
        requested_tolerance_per_cm: limit,
        resolution: if indicator <= limit {
            ComponentResolution::EstimatedResolved
        } else {
            ComponentResolution::Unresolved
        },
    })
}

fn indicators(
    value: Complex,
    derivative: Complex,
    floor: f64,
) -> Result<(Complex, f64, f64), BetaAccuracyError> {
    let denominator = derivative.norm();
    if !denominator.is_finite() || denominator == 0.0 {
        return Err(BetaAccuracyError::UnresolvedDerivative);
    }
    let correction = value / derivative;
    let mapped = floor / denominator;
    if !correction.re.is_finite()
        || !correction.im.is_finite()
        || !mapped.is_finite()
        || mapped <= 0.0
    {
        return Err(BetaAccuracyError::NonFiniteEvidence);
    }
    let indicator = correction.norm().max(mapped);
    if !indicator.is_finite() {
        return Err(BetaAccuracyError::NonFiniteEvidence);
    }
    Ok((correction, mapped, indicator))
}

impl ModePoint {
    /// Assess beta components using the retained, derivative-confirmed native
    /// floor and a fresh physical derivative in the same characteristic gauge.
    /// Does not refine the point, certify a bound, or change count completeness.
    /// Missing floor evidence is explicit unavailability, not estimated success.
    pub fn beta_accuracy_with<B: ModalDerivativeBackend>(
        &self,
        backend: B,
        local_assumption: LocalAnalyticityAssumption,
        settings: BetaAccuracySettings,
    ) -> Result<BetaAccuracyReport, BetaAccuracyError> {
        if !settings.relative_tolerance.is_finite()
            || settings.relative_tolerance < 0.0
            || !settings.absolute_tolerance_per_cm.is_finite()
            || settings.absolute_tolerance_per_cm < 0.0
        {
            return Err(BetaAccuracyError::InvalidSettings);
        }
        if !matches!(
            self.provenance().direction(),
            SearchCoordinate::InPlane { .. }
        ) {
            return Err(BetaAccuracyError::UnsupportedCoordinate);
        }
        let evaluation_backend = std::any::type_name::<B>();
        if evaluation_backend != self.backend() {
            return Err(BetaAccuracyError::BackendMismatch {
                source_backend: self.backend(),
                evaluation_backend,
            });
        }
        let native = self.evidence();
        let floor = native
            .residual_floor
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or(BetaAccuracyError::MissingFloorEvidence)?;
        let physical = self
            .local_derivatives_with(
                backend,
                &[PhysicalParameter::Beta],
                local_assumption,
                Default::default(),
            )
            .map_err(BetaAccuracyError::Request)?;
        let value = *physical
            .characteristic
            .as_ref()
            .map_err(|e| BetaAccuracyError::Characteristic(e.clone()))?;
        let derivative = physical.outcomes[0]
            .result
            .as_ref()
            .map_err(|e| BetaAccuracyError::Derivative(e.clone()))?
            .value;
        let denominator = derivative.norm();
        if !denominator.is_finite() || denominator == 0.0 {
            return Err(BetaAccuracyError::UnresolvedDerivative);
        }
        let scale = value.norm().max(native.value.norm());
        if !scale.is_finite() {
            return Err(BetaAccuracyError::NonFiniteEvidence);
        }
        if (value - native.value).norm() > 64.0 * f64::EPSILON * scale {
            return Err(BetaAccuracyError::IncompatibleGauge);
        }
        let (correction, mapped, indicator) = indicators(value, derivative, floor)?;
        let beta = self.physical_coordinate();
        Ok(BetaAccuracyReport {
            point: self.clone(),
            real: component(beta.re, indicator, settings)?,
            imaginary: component(beta.im, indicator, settings)?,
            physical_newton_correction_per_cm: correction,
            mapped_roundoff_indicator_per_cm: mapped,
            settings,
            native_evidence: native,
            physical_evidence: physical,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_tolerance_and_zero_components_are_explicit() {
        let q = component(0.0, 1e-10, BetaAccuracySettings::default()).unwrap();
        assert_eq!(q.relative_error_indicator, None);
        assert!(matches!(
            q.require_value(),
            Err(BetaAccuracyError::UnresolvedComponent { .. })
        ));
        let q = component(
            0.0,
            1e-10,
            BetaAccuracySettings {
                absolute_tolerance_per_cm: 1e-9,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(q.require_value().unwrap(), 0.0);
        assert!(
            component(
                f64::MAX,
                1.0,
                BetaAccuracySettings {
                    relative_tolerance: f64::MAX,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    #[test]
    fn constant_complex_characteristic_gauges_preserve_physical_indicators() {
        let f = Complex::new(0.04, 0.02);
        let d = Complex::new(2.0, -3.0);
        for floor in [1e-8, 1.0] {
            let (correction, mapped, indicator) = indicators(f, d, floor).unwrap();
            for scale in [
                Complex::new(0.6, 0.8) * 1e-120,
                Complex::new(0.8, -0.6) * 1e120,
                Complex::new(0.37, 0.29),
            ] {
                let (c, m, i) = indicators(f * scale, d * scale, floor * scale.norm()).unwrap();
                assert!((c - correction).norm() <= 1e-14 * correction.norm());
                assert!((m - mapped).abs() <= 1e-14 * mapped);
                assert!((i - indicator).abs() <= 1e-14 * indicator);
            }
        }
        assert!(indicators(f, Complex::new(0.0, 0.0), 1.0).is_err());
    }
}
