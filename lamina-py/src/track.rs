//! Overlap correspondences between two guided bases at one wavelength.
use crate::records as rec;
use crate::sens::direction;
use crate::solve::{Failure, M_PER_CM, Solved, recovery_settings, scalar_only};
use lamina_mode::{GuidedOverlapRegistration, GuidedTrackingError, match_guided_bases};
use serde::Serialize;

/// Matches, ambiguity clusters and unmatched modes, by mode index.
#[derive(Serialize)]
pub struct Matching {
    pub matches: Vec<[usize; 2]>,
    pub ambiguous: Vec<[Vec<usize>; 2]>,
    pub unmatched_source: Vec<usize>,
    pub unmatched_destination: Vec<usize>,
    /// β (rad/m) of each source mode predicted at the step; null where the
    /// sensitivity failed.
    pub predicted_beta_rad_per_m: Vec<Option<f64>>,
}

pub fn match_bases(
    previous: &Solved,
    next: &Solved,
    parameter: Option<rec::Parameter>,
    increment: f64,
    origins_m: [f64; 2],
    minimum_overlap_w_per_m: f64,
    ambiguity_margin: f64,
) -> Result<Matching, Failure> {
    scalar_only(previous, "tracking")?;
    scalar_only(next, "tracking")?;
    let d = parameter.map(|p| direction(previous, p)).transpose()?;
    let step = match &d {
        Some(d) => Some((d.scalar()?, increment * d.per_unit)),
        None => None,
    };
    let m = match_guided_bases(
        &previous.basis,
        &next.basis,
        step,
        GuidedOverlapRegistration {
            origins_cm: origins_m.map(|z| z / M_PER_CM),
        },
        minimum_overlap_w_per_m,
        ambiguity_margin,
        recovery_settings(&previous.record.input.request),
    )
    .map_err(|e| match e {
        GuidedTrackingError::InvalidStep => Failure::Invalid(format!(
            "{e}: bases must share wavelength, family and direction; the parameter must be at \
             fixed wavelength; thresholds must be finite and positive"
        )),
        other => Failure::Integration(format!("{other}: {other:?}")),
    })?;
    Ok(Matching {
        matches: m
            .matches
            .iter()
            .map(|x| [x.source, x.destination])
            .collect(),
        ambiguous: m
            .ambiguous
            .iter()
            .map(|c| [c.source.clone(), c.destination.clone()])
            .collect(),
        unmatched_source: m.unmatched_source,
        unmatched_destination: m.unmatched_destination,
        predicted_beta_rad_per_m: m
            .predictions
            .iter()
            .map(|p| p.as_ref().ok().map(|b| b / M_PER_CM))
            .collect(),
    })
}
