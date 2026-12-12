//! Pack the separately evidenced physical coordinate in SI.
use crate::records as rec;
use crate::solve::{M_PER_CM, c2};
use lamina_mode::core::{Channel, Polarisation};
use lamina_mode::units::Length;
use lamina_mode::{
    BetaAccuracySettings, ComponentResolution, LocalAnalyticityAssumption, ModePoint,
    PhysicalBetaRefinementFailure, PhysicalBetaRefinementSettings,
};

pub struct Controls {
    pub relative: f64,
    pub absolute: f64,
    pub matching: Option<f64>,
    pub max_updates: usize,
}

pub fn record(
    point: &ModePoint,
    input_hash: &str,
    assumption: &str,
    index: usize,
    controls: Controls,
) -> Result<rec::PhysicalBetaRefinement, Box<PhysicalBetaRefinementFailure>> {
    let Controls {
        relative,
        absolute,
        matching,
        max_updates,
    } = controls;
    let settings = PhysicalBetaRefinementSettings {
        accuracy: BetaAccuracySettings {
            relative_tolerance: relative,
            absolute_tolerance_per_cm: absolute * M_PER_CM,
        },
        max_updates,
        matching_coordinate: matching.map(|v| Length::centimetres(v / M_PER_CM)),
    };
    let report = point.refine_beta_with(
        LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness,
        settings,
    )?;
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
    let sig = point.signature().expect("validated signature");
    let native = point.evidence();
    let bounds = point.enclosure();
    let record = rec::PhysicalBetaRefinement {
        schema: rec::PHYSICAL_BETA_REFINEMENT_SCHEMA.into(),
        schema_version: 1,
        conventions: rec::Conventions::current(),
        assumption: assumption.into(),
        local_assumption: "caller_assumed_holomorphic_in_k0_and_beta_and_regular_in_thickness"
            .into(),
        input_hash: input_hash.into(),
        mode_index: index,
        source_backend: point.backend().into(),
        source_channel: match point.provenance().channel() {
            Channel::TransverseElectric => "TE",
            Channel::TransverseMagnetic => "TM",
            Channel::Coupled => "coupled",
        }
        .into(),
        polarisation: match report.polarisation {
            Polarisation::TransverseElectric => "TE",
            Polarisation::TransverseMagnetic => "TM",
        }
        .into(),
        characteristic: "core.scalar_state_ratio".into(),
        indicator_is_bound: false,
        real_axis_enforced: report.real_axis_enforced,
        channel_evaluations: report.channel_evaluations,
        original_beta_rad_per_m: c2(point.physical_coordinate() / M_PER_CM),
        beta_rad_per_m: c2(report.beta_per_cm / M_PER_CM),
        k0_rad_per_m: report.k0_per_cm / M_PER_CM,
        relative_tolerance: relative,
        absolute_tolerance_rad_per_m: absolute,
        max_updates,
        real: component(report.real),
        imaginary: component(report.imaginary),
        source: rec::PhysicalBetaSource {
            native_units: point.provenance().units().into(),
            native_coordinate: c2(native.native_coordinate),
            native_characteristic: c2(native.value),
            native_derivative: c2(native.derivative),
            native_residual_floor: native.residual_floor,
            native_enclosure: [bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max],
            exterior_roots_rad_per_m: [
                sig.left.or_else(|| sig.pairs[0].map(|p| p[0])),
                sig.right.or_else(|| sig.pairs[1].map(|p| p[0])),
            ]
            .map(|v| c2(v.expect("validated exterior") / M_PER_CM)),
        },
        runs: report.runs.map(|r| rec::PhysicalBetaRun {
            matching_z_m: r.matching_coordinate_cm * M_PER_CM,
            beta_rad_per_m: c2(r.beta_per_cm / M_PER_CM),
            residual_per_m: c2(r.residual_per_cm / M_PER_CM),
            beta_derivative: c2(r.beta_derivative),
            last_correction_rad_per_m: c2(r.last_correction_per_cm / M_PER_CM),
            denominator_condition: r.denominator_condition,
            updates: r.updates,
            evaluations: r.evaluations,
        }),
    };
    rec::check_identity(&record).map_err(|_| {
        Box::new(PhysicalBetaRefinementFailure {
            original: point.clone(),
            settings,
            cause: lamina_mode::PhysicalBetaRefinementError::NonFiniteEvidence,
        })
    })?;
    Ok(record)
}
