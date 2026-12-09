//! Owned arbitrary-amplitude mode fields; root acceptance remains unchanged.
use super::*;
use lamina_core::{FieldSampling, ModalFieldBackend, OwnedModeFields, UnscaledFieldError};
/// Explicit postprocessing policy. Strict is the backwards-compatible default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FieldRecoveryPolicy {
    #[default]
    Strict,
    /// Finite-distance fields, without certifying the tiny leakage rate.
    FiniteDistance,
}
/// Qualification is separate from root acceptance and leakage accuracy.
/// Neither variant certifies the relative accuracy of a tiny Im(beta).
#[derive(Clone, Debug)]
pub enum FieldQualification {
    /// The selected recovery path’s boundary and fresh characteristic gates passed.
    /// The recovery method documents its boundary metric.
    StrictBoundary,
    /// Conditioned finite-distance fields; leakage accuracy is not established.
    FiniteDistance {
        matching_interface: usize,
        relative_matching_defect: f64,
        reflected_boundary_defect: f64,
        reflected_characteristic: Complex,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct FieldRecoverySettings {
    pub amplitude: Complex,
    /// Explicit opt-in; strict checks remain the default.
    pub policy: FieldRecoveryPolicy,
    /// Independent matching limit for finite-distance recovery.
    pub relative_matching_limit: f64,
    /// Dimensionless relative outgoing boundary defect limit.
    pub relative_boundary_limit: f64,
    /// Absolute fresh characteristic limit, in the core backend gauge.
    pub characteristic_limit: f64,
}
impl Default for FieldRecoverySettings {
    fn default() -> Self {
        Self {
            amplitude: Complex::new(1., 0.),
            policy: FieldRecoveryPolicy::Strict,
            relative_matching_limit: 1e-8,
            relative_boundary_limit: 1e-8,
            characteristic_limit: 1e-6,
        }
    }
}
#[derive(Debug, thiserror::Error)]
pub enum FieldRecoveryError {
    #[error("normalization reevaluation failed")]
    Normalization(#[source] lamina_core::PoleNormalizationError),
    #[error("normalization source changed after evaluation")]
    NormalizationChanged,
    #[error("invalid field amplitude or residual settings")]
    InvalidSettings,
    #[error(
        "finite-distance recovery requires a positive-index isotropic open stack, real frequency and outgoing sheets away from thresholds"
    )]
    FiniteDistanceUnsupported,
    #[error("finite-distance outgoing rays are numerically unresolved")]
    FiniteDistanceConditioning,
    #[error("finite-distance interface matching defect {defect} exceeds {limit}")]
    MatchingDefect { defect: f64, limit: f64 },
    #[error("accepted branch evidence is unavailable")]
    Branch(#[source] Diagnostic),
    #[error("core homogeneous field recovery failed")]
    Core(#[source] UnscaledFieldError),
    #[error("field boundary defect {defect} exceeds {limit}")]
    BoundaryDefect { defect: f64, limit: f64 },
    #[error("fresh characteristic magnitude {residual} exceeds {limit}")]
    Characteristic { residual: f64, limit: f64 },
    /// Scalar field recovery; hybrid modes recover their six components
    /// through the 4×4 backends.
    #[error("scalar field recovery needs a TE or TM channel")]
    CoupledChannel,
}
/// Postprocessing failure owns its originating accepted point and source cause.
#[derive(Debug, thiserror::Error)]
#[error("field recovery failed: {cause}")]
pub struct FieldRecoveryFailure {
    pub point: ModePoint,
    #[source]
    pub cause: FieldRecoveryError,
}
#[derive(Clone, Debug)]
pub struct ModeFields {
    pub point: ModePoint,
    pub fields: OwnedModeFields,
    pub source_backend: &'static str,
    pub recovery_backend: &'static str,
    /// Backend seed gauge; E and H are multiplied together by amplitude.
    pub gauge: &'static str,
    pub settings: FieldRecoverySettings,
    pub source_evidence: NumericalEvidence,
    pub qualification: FieldQualification,
    pub characteristic: Complex,
    pub relative_boundary_defect: f64,
    pub seed_residual: Complex,
    pub seed_scale: f64,
}
impl ModePoint {
    /// Recover fields at the stored physical point with core sampling conventions.
    /// No discovery, refinement, principal-root replacement or QNM normalization.
    pub fn recover_fields_with<B: ModalFieldBackend<Region>>(
        &self,
        backend: B,
        sampling: &FieldSampling<f64>,
        settings: FieldRecoverySettings,
    ) -> Result<ModeFields, Box<FieldRecoveryFailure>> {
        let attempt = || {
            if ![
                settings.amplitude.re,
                settings.amplitude.im,
                settings.relative_boundary_limit,
                settings.characteristic_limit,
                settings.relative_matching_limit,
            ]
            .into_iter()
            .all(f64::is_finite)
                || settings.amplitude.norm() == 0.
                || settings.relative_boundary_limit < 0.
                || settings.characteristic_limit < 0.
                || settings.relative_matching_limit < 0.
            {
                return Err(FieldRecoveryError::InvalidSettings);
            }
            let signature = self
                .signature()
                .map_err(|e| FieldRecoveryError::Branch(e.clone()))?;
            let provenance = self.provenance();
            let polarisation = provenance
                .polarisation()
                .ok_or(FieldRecoveryError::CoupledChannel)?;
            let result = backend
                .unscaled_fields(
                    provenance.stack(),
                    signature.k0,
                    signature.k_parallel,
                    [signature.left, signature.right],
                    polarisation,
                    sampling,
                    settings.amplitude,
                )
                .map_err(FieldRecoveryError::Core)?;
            if settings.policy == FieldRecoveryPolicy::FiniteDistance {
                return super::finite_fields::recover(self, &backend, sampling, settings, result);
            }
            if result.relative_boundary_defect > settings.relative_boundary_limit {
                return Err(FieldRecoveryError::BoundaryDefect {
                    defect: result.relative_boundary_defect,
                    limit: settings.relative_boundary_limit,
                });
            }
            if result.characteristic.norm() > settings.characteristic_limit {
                return Err(FieldRecoveryError::Characteristic {
                    residual: result.characteristic.norm(),
                    limit: settings.characteristic_limit,
                });
            }
            Ok(ModeFields {
                point: self.clone(),
                fields: result.fields,
                source_backend: self.backend(),
                recovery_backend: std::any::type_name::<B>(),
                gauge: "core backend homogeneous seed",
                settings,
                source_evidence: self.evidence(),
                qualification: FieldQualification::StrictBoundary,
                characteristic: result.characteristic,
                relative_boundary_defect: result.relative_boundary_defect,
                seed_residual: result.seed_residual,
                seed_scale: result.seed_scale,
            })
        };
        attempt().map_err(|cause| {
            Box::new(FieldRecoveryFailure {
                point: self.clone(),
                cause,
            })
        })
    }
}

impl ModePoint {
    /// Arbitrary-gauge full-vector fields of a coupled point at complex beta.
    /// Uses retained branches and existing coupled field machinery. The boundary
    /// diagnostic is the largest tangential interface jump over the largest
    /// interface field component; no power or pole normalisation is implied.
    pub fn recover_coupled_fields_with<B: lamina_core::ModalDerivativeBackend>(
        &self,
        backend: B,
        sampling: &FieldSampling<f64>,
        settings: FieldRecoverySettings,
    ) -> Result<ModeFields, Box<FieldRecoveryFailure>> {
        let attempt = || {
            use lamina_core::{Channel, ExteriorSampling, LayerSampling};
            if self.provenance().channel() != Channel::Coupled {
                return Err(FieldRecoveryError::CoupledChannel);
            }
            if settings.policy != FieldRecoveryPolicy::Strict {
                return Err(FieldRecoveryError::FiniteDistanceUnsupported);
            }
            if ![
                settings.amplitude.re,
                settings.amplitude.im,
                settings.relative_boundary_limit,
                settings.characteristic_limit,
            ]
            .iter()
            .all(|v| v.is_finite())
                || settings.amplitude.norm() == 0.
                || settings.relative_boundary_limit < 0.
                || settings.characteristic_limit < 0.
            {
                return Err(FieldRecoveryError::InvalidSettings);
            }
            self.signature()
                .map_err(|e| FieldRecoveryError::Branch(e.clone()))?;
            let still = super::forms::Still::new(self)
                .map_err(|_| FieldRecoveryError::Core(UnscaledFieldError::InvalidInput))?;
            let fail = |e| FieldRecoveryError::Core(UnscaledFieldError::Backend(e));
            let characteristic = backend
                .directional_characteristic(still.direction())
                .map_err(fail)?
                .value()[()];
            if !characteristic.re.is_finite() || !characteristic.im.is_finite() {
                return Err(FieldRecoveryError::Core(
                    UnscaledFieldError::NonFiniteOutput,
                ));
            }
            if characteristic.norm() > settings.characteristic_limit {
                return Err(FieldRecoveryError::Characteristic {
                    residual: characteristic.norm(),
                    limit: settings.characteristic_limit,
                });
            }
            let provenance = self.provenance();
            let stack = provenance.stack();
            if !stack.left_termination().is_open() || !stack.right_termination().is_open() {
                return Err(FieldRecoveryError::FiniteDistanceUnsupported);
            }
            let mut interfaces = FieldSampling::new()
                .left_exterior(ExteriorSampling::point(lamina_units::Length::zero()));
            for i in 0..stack.len() {
                interfaces =
                    interfaces.layer(i, LayerSampling::uniform_with_boundaries(2, true, true));
            }
            interfaces =
                interfaces.right_exterior(ExteriorSampling::point(lamina_units::Length::zero()));
            let boundary = backend
                .directional_fields(still.direction(), &interfaces, settings.amplitude)
                .map_err(fail)?
                .fields;
            let traces = super::integration::samples(&boundary);
            if traces.len() != 2 * stack.len() + 2
                || traces
                    .iter()
                    .flatten()
                    .any(|v| !v.re.is_finite() || !v.im.is_finite())
            {
                return Err(FieldRecoveryError::Core(
                    UnscaledFieldError::NonFiniteOutput,
                ));
            }
            let mut seed_residual = Complex::ZERO;
            let mut seed_scale = 0_f64;
            for pair in traces.chunks_exact(2) {
                for c in [0, 1, 3, 4] {
                    let jump = pair[0][c] - pair[1][c];
                    if jump.norm() > seed_residual.norm() {
                        seed_residual = jump;
                    }
                    seed_scale = seed_scale.max(pair[0][c].norm()).max(pair[1][c].norm());
                }
            }
            if !seed_scale.is_finite() || seed_scale == 0. {
                return Err(FieldRecoveryError::Core(UnscaledFieldError::DegenerateSeed));
            }
            let relative_boundary_defect = seed_residual.norm() / seed_scale;
            if relative_boundary_defect > settings.relative_boundary_limit {
                return Err(FieldRecoveryError::BoundaryDefect {
                    defect: relative_boundary_defect,
                    limit: settings.relative_boundary_limit,
                });
            }
            let fields = backend
                .directional_fields(still.direction(), sampling, settings.amplitude)
                .map_err(fail)?
                .fields;
            if super::integration::samples(&fields)
                .iter()
                .flatten()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
            {
                return Err(FieldRecoveryError::Core(
                    UnscaledFieldError::NonFiniteOutput,
                ));
            }
            Ok(ModeFields {
                point: self.clone(),
                fields,
                source_backend: self.backend(),
                recovery_backend: std::any::type_name::<B>(),
                gauge: "core coupled homogeneous seed; tangential interface-trace diagnostic",
                settings,
                source_evidence: self.evidence(),
                qualification: FieldQualification::StrictBoundary,
                characteristic,
                relative_boundary_defect,
                seed_residual,
                seed_scale,
            })
        };
        attempt().map_err(|cause| {
            Box::new(FieldRecoveryFailure {
                point: self.clone(),
                cause,
            })
        })
    }
}
