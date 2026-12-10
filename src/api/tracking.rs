//! Prediction, counted correction and overlap matching for guided bases.

use super::*;
use lamina_core::{Scatter2, Scatter4};

/// One parameter step at fixed vacuum wavelength and polarization.
pub struct GuidedTrackingStep {
    pub stack: ModeStack,
    pub window: GuidedWindow,
    pub perturbation: GuidedPerturbation,
    /// Signed increment of the parameter named by the perturbation.
    pub increment: f64,
    pub registration: GuidedOverlapRegistration,
    /// Minimum absolute power overlap in W/m for a candidate correspondence.
    pub minimum_overlap: f64,
    /// Score difference within which alternative assignments remain plausible.
    pub ambiguity_margin: f64,
}

#[derive(Debug, thiserror::Error)]
pub enum GuidedTrackingError {
    #[error("invalid tracking step or incompatible source and destination bases")]
    InvalidStep,
    #[error(transparent)]
    Enumeration(#[from] EnumerationError),
    #[error(
        "overlap failed for source mode {source_index} and destination mode {destination_index}"
    )]
    Overlap {
        source_index: usize,
        destination_index: usize,
        #[source]
        error: GuidedOverlapError,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct GuidedModeMatch {
    pub source: usize,
    pub destination: usize,
    pub overlap_w_per_m: Complex,
}

#[derive(Debug)]
pub struct GuidedModeCluster {
    pub source: Vec<usize>,
    pub destination: Vec<usize>,
}

#[derive(Debug)]
pub struct GuidedTrackingResult {
    pub basis: GuidedBasis,
    /// True when independently counted local root brackets covered the new basis.
    pub used_local_correction: bool,
    /// Signed predictions in source order, with individual failure evidence.
    pub predictions: Vec<Result<f64, GuidedBetaError>>,
    pub matches: Vec<GuidedModeMatch>,
    pub ambiguous: Vec<GuidedModeCluster>,
    /// Destination indices without a plausible match.
    pub unmatched_destination: Vec<usize>,
    /// Source indices without a plausible match.
    pub unmatched_source: Vec<usize>,
}

pub fn track_guided_basis(
    previous: &GuidedBasis,
    step: GuidedTrackingStep,
) -> Result<GuidedTrackingResult, GuidedTrackingError> {
    let source_window = previous.request;
    if !step.increment.is_finite()
        || !step.minimum_overlap.is_finite()
        || step.minimum_overlap <= 0.0
        || !step.ambiguity_margin.is_finite()
        || step.ambiguity_margin < 0.0
        || step.registration.origins_cm.iter().any(|v| !v.is_finite())
        || step.perturbation.wavelength_rate() != 0.0
        || source_window.family != step.window.family
        || source_window.direction != step.window.direction
        || (source_window.wavelength.as_centimetres() - step.window.wavelength.as_centimetres())
            .abs()
            > 1e-12 * source_window.wavelength.as_centimetres()
    {
        return Err(GuidedTrackingError::InvalidStep);
    }
    let predictions = predict(previous, Some((&step.perturbation, step.increment)));
    let seeds = previous
        .is_complete()
        .then(|| {
            predictions
                .iter()
                .map(|p| p.as_ref().ok().copied())
                .collect::<Option<Vec<_>>>()
        })
        .flatten();
    let (basis, used_local_correction) = if source_window.family == ModeFamily::All {
        (enumerate_guided_modes(step.stack, step.window)?, false)
    } else {
        super::guided::search_guided_modes(
            lamina_core::Scatter2::new(),
            step.stack,
            step.window,
            seeds.as_deref(),
        )?
    };
    let matching = match_with(
        previous,
        &basis,
        &predictions,
        step.registration,
        step.minimum_overlap,
        step.ambiguity_margin,
        FieldRecoverySettings::default(),
    )?;
    Ok(GuidedTrackingResult {
        basis,
        used_local_correction,
        predictions,
        matches: matching.matches,
        ambiguous: matching.ambiguous,
        unmatched_destination: matching.unmatched_destination,
        unmatched_source: matching.unmatched_source,
    })
}

/// Each source mode's propagation constant predicted at the step, from its
/// sensitivity along `step` (perturbation and increment); the source β
/// itself without a step.
fn predict(
    previous: &GuidedBasis,
    step: Option<(&GuidedPerturbation, f64)>,
) -> Vec<Result<f64, GuidedBetaError>> {
    let Some((perturbation, increment)) = step else {
        return previous
            .modes
            .iter()
            .map(|m| Ok(m.physical_coordinate().re))
            .collect();
    };
    let backend = Scatter2::new();
    previous
        .modes
        .iter()
        .map(|mode| {
            let rate = if mode.provenance().polarisation().is_none() {
                let provenance = mode.provenance();
                let stack = provenance.stack();
                if perturbation.regional_rates().len() != stack.layers_left_to_right().len() + 2 {
                    return Err(GuidedBetaError::Direction(DirectionError::InvalidGeometry));
                }
                let tensor = |isotropic: f64, entries: [f64; 3]| {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            Complex::from(if i == j { isotropic + entries[i] } else { 0. })
                        })
                    })
                };
                let direction = HybridPerturbation {
                    thickness_rates: perturbation.thickness_rates().collect(),
                    k0_rate: 0.,
                    tensor_rates: perturbation
                        .regional_rates()
                        .iter()
                        .map(|r| {
                            [
                                tensor(r.relative_permittivity, r.permittivity_entries),
                                tensor(r.relative_permeability, r.permeability_entries),
                            ]
                        })
                        .collect(),
                    origin_velocity: perturbation.interface_velocities()[0],
                };
                mode.hybrid_beta_rate_with(&Scatter4::new(), &direction)
                    .map(|r| r.beta_rate)
                    .map_err(|e| GuidedBetaError::Evaluation(std::sync::Arc::new(e)))
            } else {
                mode.guided_beta_sensitivity_with(
                    &backend,
                    perturbation,
                    Default::default(),
                    Default::default(),
                )
                .map(|r| r.beta_rate)
            };
            rate.and_then(|rate| {
                if rate.im.abs() > 1e-9 * rate.norm().max(1.) {
                    return Err(GuidedBetaError::Ineligible);
                }
                let prediction = mode.physical_coordinate().re + increment * rate.re;
                if prediction.is_finite() {
                    Ok(prediction)
                } else {
                    Err(GuidedBetaError::NonFinite)
                }
            })
        })
        .collect()
}

/// Overlap correspondences between two guided bases at one wavelength.
#[derive(Debug)]
pub struct GuidedBasisMatching {
    /// Signed predictions in source order, with individual failure evidence.
    pub predictions: Vec<Result<f64, GuidedBetaError>>,
    pub matches: Vec<GuidedModeMatch>,
    pub ambiguous: Vec<GuidedModeCluster>,
    /// Destination indices without a plausible match.
    pub unmatched_destination: Vec<usize>,
    /// Source indices without a plausible match.
    pub unmatched_source: Vec<usize>,
}

/// Match the modes of `next` to those of `previous` (one wavelength, one
/// family and direction) by power overlap, breaking ties with each source
/// mode's β predicted along `step` (perturbation and signed increment) when
/// given. The correspondence rule is that of [`track_guided_basis`]: a
/// one-to-one component of plausible pairs between complete bases is a
/// match, anything else a cluster or unmatched. `settings` applies to every
/// mode-field recovery in the overlaps (use k0-relative limits for
/// micron-scale stacks).
pub fn match_guided_bases(
    previous: &GuidedBasis,
    next: &GuidedBasis,
    step: Option<(&GuidedPerturbation, f64)>,
    registration: GuidedOverlapRegistration,
    minimum_overlap: f64,
    ambiguity_margin: f64,
    settings: FieldRecoverySettings,
) -> Result<GuidedBasisMatching, GuidedTrackingError> {
    let (a, b) = (previous.request, next.request);
    if !minimum_overlap.is_finite()
        || minimum_overlap <= 0.0
        || !ambiguity_margin.is_finite()
        || ambiguity_margin < 0.0
        || registration.origins_cm.iter().any(|v| !v.is_finite())
        || step.is_some_and(|(p, inc)| !inc.is_finite() || p.wavelength_rate() != 0.0)
        || a.family != b.family
        || a.direction != b.direction
        || (a.wavelength.as_centimetres() - b.wavelength.as_centimetres()).abs()
            > 1e-12 * a.wavelength.as_centimetres()
    {
        return Err(GuidedTrackingError::InvalidStep);
    }
    let predictions = predict(previous, step);
    let matching = match_with(
        previous,
        next,
        &predictions,
        registration,
        minimum_overlap,
        ambiguity_margin,
        settings,
    )?;
    Ok(GuidedBasisMatching {
        predictions,
        ..matching
    })
}

fn match_with(
    previous: &GuidedBasis,
    basis: &GuidedBasis,
    predictions: &[Result<f64, GuidedBetaError>],
    registration: GuidedOverlapRegistration,
    minimum_overlap: f64,
    ambiguity_margin: f64,
    settings: FieldRecoverySettings,
) -> Result<GuidedBasisMatching, GuidedTrackingError> {
    match_with_pairing(
        previous,
        basis,
        predictions,
        minimum_overlap,
        ambiguity_margin,
        |a, b| {
            if previous.request.family == ModeFamily::All {
                super::overlap::coupled_power_overlap([a, b], registration)
            } else {
                guided_power_overlap_with(&Scatter2::new(), [a, b], registration, settings)
            }
        },
    )
}

fn match_with_pairing(
    previous: &GuidedBasis,
    basis: &GuidedBasis,
    predictions: &[Result<f64, GuidedBetaError>],
    minimum_overlap: f64,
    ambiguity_margin: f64,
    pairing: impl Fn(&ModePoint, &ModePoint) -> Result<GuidedOverlap, GuidedOverlapError>,
) -> Result<GuidedBasisMatching, GuidedTrackingError> {
    let n = previous.modes.len();
    let m = basis.modes.len();
    let mut row_best = vec![0.0_f64; n];
    let mut col_best = vec![0.0_f64; m];
    let mut candidates = Vec::new();
    for (i, a) in previous.modes.iter().enumerate() {
        let predicted = predictions[i]
            .as_ref()
            .copied()
            .unwrap_or(a.physical_coordinate().re);
        for (j, b) in basis.modes.iter().enumerate() {
            let pair = pairing(a, b).map_err(|error| GuidedTrackingError::Overlap {
                source_index: i,
                destination_index: j,
                error,
            })?;
            let overlap = pair.power_w_per_m.norm();
            if overlap < minimum_overlap {
                continue;
            }
            let beta = b.physical_coordinate().re;
            // Fractional propagation-constant discrepancy only breaks overlap ties.
            let score = overlap / (1.0 + (beta - predicted).abs() / beta.abs().max(1.0));
            candidates.push((
                GuidedModeMatch {
                    source: i,
                    destination: j,
                    overlap_w_per_m: pair.power_w_per_m,
                },
                score,
            ));
            row_best[i] = row_best[i].max(score);
            col_best[j] = col_best[j].max(score);
        }
    }
    let mut by_source = vec![Vec::new(); n];
    let mut by_destination = vec![Vec::new(); m];
    for (edge, score) in candidates {
        if score + ambiguity_margin >= row_best[edge.source]
            && score + ambiguity_margin >= col_best[edge.destination]
        {
            by_source[edge.source].push(edge);
            by_destination[edge.destination].push(edge.source);
        }
    }
    // A complete positive scalar Sturm family has a fixed node order. An
    // isolated overlap edge contradicting it is not an established identity.
    // Add diagnostic alternatives to the ambiguity graph, never an artificial
    // nonzero overlap or an order-selected replacement match. Existing explicit
    // ambiguity stays unchanged. Hybrid order changes diagnose uncertainty only;
    // partial windows gain no such inference.
    let full_window = |b: &GuidedBasis| {
        b.is_complete()
            && b.labels.len() == b.modes.len()
            && b.request.abs_beta[1] >= b.upper_bound
            && b.request.abs_beta[0] <= b.light_line + b.request.cutoff_margin
    };
    let mut diagnostic_by_source = vec![Vec::new(); n];
    if full_window(previous) && full_window(basis) {
        let hybrid = previous.labels.contains(&ModeLabel::Hybrid)
            || basis.labels.contains(&ModeLabel::Hybrid);
        let mut diagnostic_links = Vec::new();
        for (i, edges) in by_source.iter().enumerate() {
            if edges.len() != 1 {
                continue;
            }
            let j = edges[0].destination;
            if by_destination[j].len() != 1 {
                continue;
            }
            if hybrid {
                // Spectral-order changes can conceal crossings/turning points.
                // Diagnose uncertainty; never force an index-selected match.
                if i != j {
                    if j < n {
                        diagnostic_links.push((j, j));
                    }
                    if i < m {
                        diagnostic_links.push((i, i));
                    }
                }
                continue;
            }
            let a = previous.labels[i];
            let b = basis.labels[j];
            let ia = previous.labels[..i].iter().filter(|l| **l == a).count();
            let jb = basis.labels[..j].iter().filter(|l| **l == b).count();
            if a == b && ia == jb {
                continue;
            }
            if let Some((source, _)) = previous
                .labels
                .iter()
                .enumerate()
                .filter(|(_, l)| **l == b)
                .nth(jb)
            {
                diagnostic_links.push((source, j));
            }
            if let Some((destination, _)) = basis
                .labels
                .iter()
                .enumerate()
                .filter(|(_, l)| **l == a)
                .nth(ia)
            {
                diagnostic_links.push((i, destination));
            }
        }
        for (source, destination) in diagnostic_links {
            if !by_destination[destination].contains(&source) {
                // Graph-only evidence: do not invent a numerical overlap.
                diagnostic_by_source[source].push(destination);
                by_destination[destination].push(source);
            }
        }
    }
    let mut visited_source = vec![false; n];
    let mut visited_destination = vec![false; m];
    let mut matches = Vec::new();
    let mut ambiguous = Vec::new();
    let mut unmatched_source = Vec::new();
    for (i, edges) in by_source.iter().enumerate() {
        if edges.is_empty() && diagnostic_by_source[i].is_empty() {
            unmatched_source.push(i);
            continue;
        }
        if visited_source[i] {
            continue;
        }
        let mut source = Vec::new();
        let mut destination = Vec::new();
        let mut pending = vec![i];
        visited_source[i] = true;
        while let Some(index) = pending.pop() {
            source.push(index);
            for j in by_source[index]
                .iter()
                .map(|edge| edge.destination)
                .chain(diagnostic_by_source[index].iter().copied())
            {
                if !visited_destination[j] {
                    visited_destination[j] = true;
                    destination.push(j);
                    for &next in &by_destination[j] {
                        if !visited_source[next] {
                            visited_source[next] = true;
                            pending.push(next);
                        }
                    }
                }
            }
        }
        if source.len() == 1
            && destination.len() == 1
            && previous.is_complete()
            && basis.is_complete()
        {
            matches.push(edges[0]);
        } else {
            source.sort_unstable();
            destination.sort_unstable();
            ambiguous.push(GuidedModeCluster {
                source,
                destination,
            });
        }
    }
    let unmatched_destination = by_destination
        .iter()
        .enumerate()
        .filter_map(|(j, edges)| edges.is_empty().then_some(j))
        .collect();
    Ok(GuidedBasisMatching {
        predictions: vec![],
        matches,
        ambiguous,
        unmatched_destination,
        unmatched_source,
    })
}
