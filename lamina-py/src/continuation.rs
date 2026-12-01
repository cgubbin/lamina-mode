//! Continuation of one mode of a complete guided basis over wavelengths.
use crate::solve::{Failure, M_PER_CM, Solved, point, tabulated};
use lamina_mode::core::{Scatter2, Scatter4, Transfer4};
use lamina_mode::{
    AnalyticAssumption, BranchFailure, BranchSettings, BranchTrace, LocalAnalyticityAssumption,
    continue_guided_mode,
};
use serde::Serialize;
use std::f64::consts::TAU;

/// One mode continued to each requested wavelength.
#[derive(Serialize)]
pub struct Continuation {
    pub mode_index: usize,
    pub wavelength_m: Vec<f64>,
    /// β (rad/m) at each requested wavelength reached; null from the stop on.
    pub beta_rad_per_m: Vec<Option<[f64; 2]>>,
    /// Native-chart station radius of every accepted point.
    pub radii: Vec<f64>,
    /// Crowded charts that were shrunk: (k0 rad/m, root count).
    pub shrinks: Vec<(f64, usize)>,
    /// Why the continuation stopped, and the wavelength it was aiming for.
    pub stop: Option<Stop>,
}

#[derive(Serialize)]
pub struct Stop {
    pub cause: String,
    pub kind: &'static str,
    pub wavelength_m: f64,
}

fn kind(cause: &BranchFailure) -> &'static str {
    match cause {
        BranchFailure::NeighbourUnresolved { .. } => "neighbour_unresolved",
        BranchFailure::PredictionUncertain { .. } => "prediction_uncertain",
        BranchFailure::SingularityTooClose { .. } => "singularity_too_close",
        BranchFailure::RootCount { .. } => "root_count",
        BranchFailure::Exterior => "exterior",
        _ => "failed",
    }
}

pub fn continue_mode(
    solved: &Solved,
    index: usize,
    wavelengths_m: &[f64],
    radius: f64,
) -> Result<Continuation, Failure> {
    if solved.record.completeness != crate::records::Completeness::Complete {
        return Err(Failure::Invalid(
            "continuation needs a complete basis: its ladder of neighbours must be certified"
                .into(),
        ));
    }
    let seed = point(solved, index)?;
    if tabulated(&solved.record.input.stack) {
        return Err(Failure::Invalid(
            "continuation assumes materials analytic in k0; tabulated materials are not".into(),
        ));
    }
    if wavelengths_m.is_empty() || wavelengths_m.iter().any(|w| !(w.is_finite() && *w > 0.)) {
        return Err(Failure::Invalid(
            "wavelengths must be finite and positive".into(),
        ));
    }
    if !(radius.is_finite() && radius > 0.) {
        return Err(Failure::Invalid(format!(
            "radius must be finite and positive, got {radius}"
        )));
    }
    let targets: Vec<f64> = wavelengths_m.iter().map(|w| TAU / (w / M_PER_CM)).collect();
    let k0 = TAU / (solved.record.input.request.wavelength_m / M_PER_CM);
    let settings = BranchSettings {
        local_assumption:
            LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness,
        domain_assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
        radius,
        minimum_step: 1e-9 * k0,
        retries: 60,
        refinement: seed.config(),
        slope: Default::default(),
    };
    let to_m = |k: f64| TAU / k * M_PER_CM;
    // Each point continues with the backend it was solved with: the coupled
    // count falls back to Transfer4 where Scatter4 refuses.
    let backend = seed.backend();
    let continued = if backend.ends_with("Scatter2") {
        continue_guided_mode(&solved.basis, index, Scatter2::new(), &targets, settings)
    } else if backend.ends_with("Scatter4") {
        continue_guided_mode(&solved.basis, index, Scatter4::new(), &targets, settings)
    } else {
        continue_guided_mode(&solved.basis, index, Transfer4, &targets, settings)
    };
    let trace: BranchTrace = match continued {
        // Guard B: the neighbour is closer than roots can be resolved; report
        // it as a stop before the first wavelength rather than an error.
        Err(cause @ BranchFailure::NeighbourUnresolved { .. }) => {
            return Ok(Continuation {
                mode_index: index,
                wavelength_m: wavelengths_m.to_vec(),
                beta_rad_per_m: vec![None; targets.len()],
                radii: vec![],
                shrinks: vec![],
                stop: Some(Stop {
                    kind: kind(&cause),
                    cause: cause.to_string(),
                    wavelength_m: to_m(targets[0]),
                }),
            });
        }
        other => other,
    }
    .map_err(|e| match e {
        BranchFailure::InvalidRequest => Failure::Invalid(
            "continuation needs a complete basis, wavelengths monotone away from the \
                 basis's own, and (on the coupled channel) isotropic open exteriors"
                .into(),
        ),
        other => Failure::Fields(format!("{other}: {other:?}")),
    })?;
    let beta = targets
        .iter()
        .map(|t| {
            trace
                .destinations
                .iter()
                .rposition(|d| d == t)
                .map(|i| trace.points[i + 1].physical_coordinate() / M_PER_CM)
                .map(|b| [b.re, b.im])
        })
        .collect();
    Ok(Continuation {
        mode_index: index,
        wavelength_m: wavelengths_m.to_vec(),
        beta_rad_per_m: beta,
        radii: trace.radii.clone(),
        shrinks: trace
            .shrinks
            .iter()
            .map(|&(k, n, _)| (k / M_PER_CM, n))
            .collect(),
        stop: trace.stop.as_ref().map(|s| Stop {
            cause: s.cause.to_string(),
            kind: kind(&s.cause),
            wavelength_m: to_m(s.requested),
        }),
    })
}
