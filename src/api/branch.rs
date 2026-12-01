//! Local dispersion branches over real control coordinates in inverse centimetres.
use super::*;
use crate::problem as p;
use crate::problem::material::{self, Channel};
use lamina_core::{
    Backend, ComplexPlane, ModalDerivativeBackend, PlaneWaveDeterminant,
    ProjectPlaneWaveModeDeterminant, StackRegion,
};

#[derive(Debug, Clone, Copy)]
pub struct BranchSettings {
    pub local_assumption: LocalAnalyticityAssumption,
    pub domain_assumption: AnalyticAssumption,
    /// Half-width in the station's native chart units.
    pub radius: f64,
    /// Smallest subdivided interval in inverse centimetres.
    pub minimum_step: f64,
    /// Maximum total subdivisions per requested station.
    pub retries: usize,
    pub refinement: RefinementConfig,
    /// Threshold for the physical implicit derivative denominator.
    pub slope: ImplicitSlopeSettings,
}

#[derive(Debug, thiserror::Error)]
pub enum BranchFailure {
    #[error("invalid continuation schedule, settings, or source backend")]
    InvalidRequest,
    #[error("exterior cutoff or ambiguous sheet transport")]
    Exterior,
    #[error("physical derivative unavailable: {0}")]
    Derivative(String),
    #[error(transparent)]
    Slope(#[from] ImplicitSlopeFailure),
    #[error("local correction failed: {0}")]
    Correction(String),
    #[error("station domain failed: {0}")]
    Domain(String),
    /// The corrector region does not hold exactly one root: none when the
    /// predictor has lost the branch, several when neighbouring roots lie
    /// within the chart radius (a near-degenerate group at this station).
    /// The step is refused rather than corrected onto an unknown root.
    #[error("the corrector region holds {zeros} roots, not one")]
    RootCount {
        zeros: usize,
        /// The corrector region in the station's native chart.
        bounds: Rect<f64>,
    },
    #[error("the roots in the corrector region could not be counted ({0:?})")]
    Uncounted(RootCountFailure),
    /// A crowded corrector region still holds several roots at the smallest
    /// radius allowed (the minimum step): the branch's neighbour cannot be
    /// separated from it, so no root is accepted.
    #[error("{zeros} roots remain within radius {radius} of the prediction: neighbour unresolved")]
    NeighbourUnresolved {
        /// The smallest radius tried, in the station's native chart.
        radius: f64,
        zeros: usize,
        bounds: Rect<f64>,
    },
    /// A declared singularity or exclusion lies closer to the prediction
    /// than twice the minimum step.
    #[error("a declared exclusion ({reason:?}) lies within {distance} of the prediction")]
    SingularityTooClose { distance: f64, reason: String },
    /// The predictor's estimated error at the accepted point exceeds a
    /// quarter of the station radius, even at the smallest radius and step:
    /// the root counted may not be the branch's own, so none is accepted.
    #[error("predictor error {estimate} exceeds a quarter of radius {radius}: identity uncertain")]
    PredictionUncertain { estimate: f64, radius: f64 },
}

/// Why the roots in a corrector region could not be counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootCountFailure {
    /// A root on or within round-off of the region's boundary.
    BoundaryRoot,
    /// The characteristic could not be evaluated on the boundary, or its
    /// winding was not a non-negative integer.
    NonIntegerWinding,
}

impl BranchTrace {
    /// Refused steps and the stop whose corrector region held several roots:
    /// near-degenerate neighbours of the branch, as (attempted control
    /// coordinate, root count, region in the native chart).
    ///
    /// Charts that were crowded and then shrunk to one root (see
    /// [`BranchTrace::shrinks`]) are included.
    pub fn near_degenerate(&self) -> Vec<(f64, usize, Rect<f64>)> {
        self.retries
            .iter()
            .map(|(at, cause)| (*at, cause))
            .chain(self.stop.iter().map(|stop| (stop.attempted, &stop.cause)))
            .filter_map(|(at, cause)| match cause {
                BranchFailure::RootCount { zeros, bounds }
                | BranchFailure::NeighbourUnresolved { zeros, bounds, .. }
                    if *zeros > 1 =>
                {
                    Some((at, *zeros, *bounds))
                }
                _ => None,
            })
            .chain(self.shrinks.iter().copied())
            .collect()
    }
}

/// The two members of an isotropic exterior's pair: equal up to round-off.
pub(super) fn same_wave(p: &[Complex; 2]) -> bool {
    (p[0] - p[1]).norm() <= 1e-12 * p[0].norm().max(p[1].norm())
}

/// The open exteriors' κ: the scalar of a TE or TM point, or the shared member
/// of an isotropic exterior's pair on the coupled channel.
fn isotropic_exteriors(signature: &BranchSignature) -> Option<[Complex; 2]> {
    let side = |scalar: Option<Complex>, pair: Option<[Complex; 2]>| {
        scalar.or(pair.filter(same_wave).map(|p| p[0]))
    };
    Some([
        side(signature.left, signature.pairs[0])?,
        side(signature.right, signature.pairs[1])?,
    ])
}

/// Distance from `z` to the rectangle `r` (zero inside it).
fn distance_to(z: Complex, r: crate::conformal::ConformalRegion<f64>) -> f64 {
    let ((x0, x1), (y0, y1)) = (r.real_bounds(), r.imaginary_bounds());
    let dx = (x0 - z.re).max(z.re - x1).max(0.);
    let dy = (y0 - z.im).max(z.im - y1).max(0.);
    dx.hypot(dy)
}

/// Require the corrector region to hold exactly one root.
fn one_root(
    counted: Result<(usize, Complex), crate::winding::WindingFailure>,
    bounds: Rect<f64>,
) -> Result<(), BranchFailure> {
    use crate::winding::WindingFailure;
    match counted {
        Ok((1, _)) => Ok(()),
        Ok((zeros, _)) => Err(BranchFailure::RootCount { zeros, bounds }),
        Err(WindingFailure::BoundaryZero) => {
            Err(BranchFailure::Uncounted(RootCountFailure::BoundaryRoot))
        }
        Err(WindingFailure::NonInteger) => Err(BranchFailure::Uncounted(
            RootCountFailure::NonIntegerWinding,
        )),
    }
}
#[derive(Debug)]
pub struct BranchStop {
    pub requested: f64,
    pub attempted: f64,
    pub cause: BranchFailure,
}
#[derive(Debug)]
pub struct BranchTrace {
    /// Seed followed by every accepted point, including inserted stations.
    pub points: Vec<ModePoint>,
    /// Requested destination for each accepted step after the seed.
    pub destinations: Vec<f64>,
    /// Failed attempted coordinates and causes for intervals later subdivided.
    pub retries: Vec<(f64, BranchFailure)>,
    /// The station radius used for each accepted point after the seed, in
    /// the station's native chart: the caller's largest radius, capped near
    /// declared singularities and halved while the chart was crowded.
    pub radii: Vec<f64>,
    /// Crowded charts that were shrunk until they held one root: (attempted
    /// control coordinate, root count, region in the native chart).
    pub shrinks: Vec<(f64, usize, Rect<f64>)>,
    pub stop: Option<BranchStop>,
}

/// The real coordinate held fixed at a station.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Vacuum wavenumber k0 fixed; β solved.
    K0,
    /// In-plane wavenumber β fixed; k0 solved.
    Beta,
}

/// The frequency-domain evidence of a station that solves k0 directly, for a
/// point found on another chart.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyStation {
    pub continuation: ContinuationConfig,
    pub exterior_assumption: ExteriorAnalyticAssumption,
    pub exclusions: Vec<FrequencyExclusion>,
}

pub(super) struct Station<'a> {
    pub control: Control,
    pub target: f64,
    pub prediction: Complex,
    pub radius: f64,
    pub frequency: Option<&'a FrequencyStation>,
    pub domain_assumption: AnalyticAssumption,
}

fn control_value(point: &ModePoint) -> f64 {
    match point.provenance().direction() {
        SearchCoordinate::InPlane { fixed_k0 } => fixed_k0,
        SearchCoordinate::Spectral { fixed_k_parallel } => fixed_k_parallel,
    }
}

impl ModePoint {
    /// Trace a local root over strictly monotone real targets, excluding the seed.
    pub fn continue_with<B, E>(
        &self,
        backend: B,
        targets: &[f64],
        settings: BranchSettings,
    ) -> Result<BranchTrace, BranchFailure>
    where
        B: Backend<p::J, ComplexPlane, Entries = E> + ModalDerivativeBackend + Clone,
        E: ProjectPlaneWaveModeDeterminant<Determinant = PlaneWaveDeterminant<p::J>>,
    {
        let config = settings
            .refinement
            .resolve(self.root.provenance().wavenumber())
            .validate()
            .map_err(|_| BranchFailure::InvalidRequest)?;
        let start = control_value(self);
        let mut previous = start;
        if settings.slope.validate().is_err()
            || settings.refinement.max_updates == 0
            || settings.refinement.max_evaluations < 2
            || settings.refinement.max_backtracks == 0
            || self.backend() != std::any::type_name::<B>()
            || targets.is_empty()
            || !settings.radius.is_finite()
            || settings.radius <= 0.
            || !settings.minimum_step.is_finite()
            || settings.minimum_step <= 0.
            || targets.iter().any(|&target| {
                let delta = target - previous;
                previous = target;
                !delta.is_finite() || delta == 0. || delta.signum() != (targets[0] - start).signum()
            })
        {
            return Err(BranchFailure::InvalidRequest);
        }
        let mut trace = BranchTrace {
            points: vec![self.clone()],
            destinations: vec![],
            retries: vec![],
            radii: vec![],
            shrinks: vec![],
            stop: None,
        };
        // N5: the working radius, halved (for the rest of the trace) whenever a
        // chart is crowded. The crowded step is also subdivided, so the
        // prediction error (quadratic in the step) falls faster than the
        // radius and the one root then counted is the branch's own.
        let mut radius = settings.radius;
        for &requested in targets {
            let mut pending = vec![requested];
            let mut retries = settings.retries;
            while let Some(target) = pending.pop() {
                let last = trace.points.last().unwrap();
                let step = target - control_value(last);
                // Guard A: accept a counted root only while the predictor
                // provably could not have reached a neighbour.
                let outcome = last
                    .branch_step(backend.clone(), target, settings, radius, config)
                    .and_then(|(point, used, slope)| {
                        match last.predictor_error(&point, backend.clone(), slope, step, &settings)
                        {
                            Some(estimate) if estimate > 0.25 * used => {
                                Err(BranchFailure::PredictionUncertain {
                                    estimate,
                                    radius: used,
                                })
                            }
                            _ => Ok((point, used)),
                        }
                    });
                match outcome {
                    Ok((point, radius)) => {
                        trace.destinations.push(requested);
                        trace.radii.push(radius);
                        trace.points.push(point)
                    }
                    // Neither a smaller step nor a smaller chart separates
                    // these: stop rather than spend the retries.
                    Err(
                        cause @ (BranchFailure::NeighbourUnresolved { .. }
                        | BranchFailure::SingularityTooClose { .. }),
                    ) => {
                        trace.stop = Some(BranchStop {
                            requested,
                            attempted: target,
                            cause,
                        });
                        return Ok(trace);
                    }
                    Err(
                        cause @ (BranchFailure::RootCount { .. }
                        | BranchFailure::PredictionUncertain { .. }),
                    ) if !matches!(cause, BranchFailure::RootCount { zeros, .. } if zeros <= 1) => {
                        let here = control_value(last);
                        let mid = here + (target - here) * 0.5;
                        let cannot_split = retries == 0
                            || mid == target
                            || mid == here
                            || (mid - here).abs() < settings.minimum_step;
                        let crowded = matches!(cause, BranchFailure::RootCount { .. });
                        if (crowded && 0.5 * radius < settings.minimum_step) || cannot_split {
                            let cause = match cause {
                                BranchFailure::RootCount { zeros, bounds } => {
                                    BranchFailure::NeighbourUnresolved {
                                        radius,
                                        zeros,
                                        bounds,
                                    }
                                }
                                other => other,
                            };
                            trace.stop = Some(BranchStop {
                                requested,
                                attempted: target,
                                cause,
                            });
                            return Ok(trace);
                        }
                        retries -= 1;
                        // A crowded chart needs a smaller radius and step; an
                        // uncertain prediction needs only a smaller step (its
                        // error falls as the step squared), since shrinking
                        // the radius would tighten the bound it must meet.
                        if let BranchFailure::RootCount { zeros, bounds } = cause {
                            trace.shrinks.push((target, zeros, bounds));
                            radius *= 0.5;
                        } else {
                            trace.retries.push((target, cause));
                        }
                        pending.extend([target, mid]);
                    }
                    Err(cause) => {
                        let here = control_value(last);
                        let mid = here + (target - here) * 0.5;
                        if retries == 0
                            || mid == target
                            || mid == here
                            || (mid - here).abs() < settings.minimum_step
                        {
                            trace.stop = Some(BranchStop {
                                requested,
                                attempted: target,
                                cause,
                            });
                            return Ok(trace);
                        }
                        retries -= 1;
                        trace.retries.push((target, cause));
                        pending.extend([target, mid]);
                    }
                }
            }
        }
        Ok(trace)
    }
    /// One step to `target` with station radius `radius`, capped at half the
    /// distance to the nearest declared exclusion (frequency stations).
    /// Returns the accepted point and the radius used.
    fn branch_step<B, E>(
        &self,
        backend: B,
        target: f64,
        s: BranchSettings,
        radius: f64,
        config: crate::refinement::ValidatedConfig,
    ) -> Result<(Self, f64, Complex), BranchFailure>
    where
        B: Backend<p::J, ComplexPlane, Entries = E> + ModalDerivativeBackend + Clone,
        E: ProjectPlaneWaveModeDeterminant<Determinant = PlaneWaveDeterminant<p::J>>,
    {
        let spatial = self.provenance().strategy() == Strategy::Propagation;
        let control = if spatial { Control::K0 } else { Control::Beta };
        let slope = self.slope(backend.clone(), control, &s)?;
        let prediction = self.physical_coordinate() + slope * (target - control_value(self));
        let mut radius = radius;
        // N4: frequency stations stay clear of declared exclusions in k0,
        // whether declared directly or cut as holes from a tiled box.
        if !spatial
            && let Some(frequency) = self.provenance().frequency()
            && let Some((distance, reason)) = frequency
                .exclusions
                .iter()
                .chain(&frequency.holes)
                .map(|e| {
                    (
                        distance_to(prediction, e.region.bounds()),
                        format!("{:?}", e.reason),
                    )
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
        {
            if 0.5 * distance < s.minimum_step {
                return Err(BranchFailure::SingularityTooClose { distance, reason });
            }
            radius = radius.min(0.5 * distance);
        }
        let point = self.station(
            backend,
            Station {
                control,
                target,
                prediction,
                radius,
                frequency: None,
                domain_assumption: s.domain_assumption,
            },
            config,
        )?;
        Ok((point, radius, slope))
    }

    /// Guard A: the predictor's error at `next`, half the change of slope over
    /// the step times the step, in the native chart (via the step's own
    /// Δz/Δ(free coordinate)). `None` when it cannot be formed.
    fn predictor_error<B>(
        &self,
        next: &Self,
        backend: B,
        slope: Complex,
        step: f64,
        s: &BranchSettings,
    ) -> Option<f64>
    where
        B: ModalDerivativeBackend + Clone,
    {
        let control = match self.provenance().strategy() == Strategy::Propagation {
            true => Control::K0,
            false => Control::Beta,
        };
        let after = next.slope(backend, control, s).ok()?;
        let error = 0.5 * (after - slope).norm() * step.abs();
        let conformal = |p: &Self| p.provenance().coordinate_kind() == CoordinateKind::Conformal;
        if conformal(self) && conformal(next) {
            let free = (next.physical_coordinate() - self.physical_coordinate()).norm();
            let native = (next.native_coordinate() - self.native_coordinate()).norm();
            return (free > 0.).then(|| error * native / free);
        }
        // A seed of the coupled β-plane count (native coordinate β) and a
        // station point (native z): convert with the chart's dz/dβ.
        Some(error * chart_scale(next)?)
    }

    /// The rate of the free coordinate per unit of `control` at this point:
    /// dβ/dk0 under k0 control, dk0/dβ under β control.
    pub(super) fn slope<B>(
        &self,
        backend: B,
        control: Control,
        s: &BranchSettings,
    ) -> Result<Complex, BranchFailure>
    where
        B: ModalDerivativeBackend + Clone,
    {
        let derivative = self
            .local_derivatives_with(
                backend,
                &[PhysicalParameter::K0, PhysicalParameter::Beta],
                s.local_assumption,
                Default::default(),
            )
            .map_err(|e| BranchFailure::Derivative(e.to_string()))?;
        Ok(derivative
            .implicit_slope(
                match control {
                    Control::K0 => ImplicitSlopeRequest::BetaPerK0,
                    Control::Beta => ImplicitSlopeRequest::K0PerBeta,
                },
                s.slope,
            )?
            .value)
    }

    /// Correct `prediction` of the free coordinate at the control value
    /// `target`. k0 control solves β on the in-plane chart; β control solves
    /// k0 on the spectral chart of a stack with constant exteriors seeded on
    /// it, else directly in k0, with the frequency evidence of the source
    /// point or `frequency`.
    pub(super) fn station<B, E>(
        &self,
        backend: B,
        station: Station<'_>,
        config: crate::refinement::ValidatedConfig,
    ) -> Result<Self, BranchFailure>
    where
        B: Backend<p::J, ComplexPlane, Entries = E> + ModalDerivativeBackend + Clone,
        E: ProjectPlaneWaveModeDeterminant<Determinant = PlaneWaveDeterminant<p::J>>,
    {
        let Station {
            control,
            target,
            prediction,
            radius,
            frequency,
            domain_assumption,
        } = station;
        let provenance = self.provenance();
        let strategy = provenance.strategy();
        let spatial = control == Control::K0;
        let (k, b) = if spatial {
            (target.into(), prediction)
        } else {
            (prediction, target.into())
        };
        let old = self.signature().map_err(|_| BranchFailure::Exterior)?;
        let stack = provenance.stack();
        // The coupled channel (B2) continues isotropic open exteriors, whose two
        // waves share either scalar channel's κ; its stations solve on the
        // coupled in-plane chart only.
        let coupled = provenance.polarisation().is_none();
        if coupled
            && (!spatial
                || [stack.left_exterior(), stack.right_exterior()]
                    .iter()
                    .any(|m| m.scalar().is_none()))
        {
            return Err(BranchFailure::InvalidRequest);
        }
        let pol = provenance
            .polarisation()
            .unwrap_or(lamina_core::Polarisation::TransverseElectric);
        let [left, right] = isotropic_exteriors(old).ok_or(BranchFailure::Exterior)?;
        // Continue each accepted root along the physical predictor segment.
        // The caller declares a regular neighbourhood covering these steps.
        let continue_root = |mut r: Complex, region, mat| {
            let mut channel = None;
            for part in 1..=8 {
                let t = f64::from(part) / 8.;
                let freq = old.k0 + (k - old.k0) * t;
                let beta = old.k_parallel + (b - old.k_parallel) * t;
                let tensors =
                    material::tensors(region, mat, freq).map_err(|_| BranchFailure::Exterior)?;
                let seen = Channel::of(&tensors, pol);
                let ratio = seen.kappa_squared(freq, beta) / (r * r);
                if !(ratio.re > 0. && (ratio - 1.).norm() < 0.75) {
                    return Err(BranchFailure::Exterior);
                }
                r *= ratio.sqrt();
                channel = Some(seen);
            }
            channel.map(|c| (r, c)).ok_or(BranchFailure::Exterior)
        };
        let sides = [
            continue_root(left, StackRegion::LeftExterior, stack.left_exterior())?,
            continue_root(right, StackRegion::RightExterior, stack.right_exterior())?,
        ];
        let roots = sides.map(|(r, _)| r);
        let chi = sides.map(|(_, c)| c.chi());
        // The chart's κ_χ: each root without its channel's √s.
        let unscaled = sides.map(|(r, c)| c.scale().map_or(r, |s| r / s.sqrt()));
        let fail = |e: String| BranchFailure::Domain(e);
        let (root, signature, enclosure) = if !spatial && strategy != Strategy::ConformalSpectral {
            let source = provenance
                .frequency()
                .map(|f| FrequencyStation {
                    continuation: f.continuation,
                    exterior_assumption: f.exterior_assumption,
                    // Holes cut from the source box stay declared along the
                    // trace, so later stations keep clear of them (N4).
                    exclusions: f.exclusions.iter().chain(&f.holes).cloned().collect(),
                })
                .or(frequency.cloned())
                .ok_or(BranchFailure::InvalidRequest)?;
            let problem =
                p::frequency::FrequencyProblem::frequency(stack.clone(), target, pol, backend)
                    .map_err(|e| fail(e.to_string()))?;
            let domain = problem
                .frequency_domain(
                    FrequencyDomainInput {
                        bounds: FrequencyRegion::new(
                            k.re - radius,
                            k.re + radius,
                            k.im - radius,
                            k.im + radius,
                        )
                        .map_err(|e| fail(e.to_string()))?,
                        reference: FrequencyReference::Explicit(ExteriorReferenceValues {
                            frequency: k,
                            kappa: roots,
                        }),
                        continuation: source.continuation,
                        exclusions: source.exclusions.clone(),
                        exterior_assumption: source.exterior_assumption,
                    },
                    domain_assumption,
                )
                .map_err(|e| fail(e.to_string()))?;
            let bounds = Rect {
                x_min: k.re - radius,
                x_max: k.re + radius,
                y_min: k.im - radius,
                y_max: k.im + radius,
            };
            one_root(problem.zeros_in(&domain), bounds)?;
            problem.corrected_point(&domain, k, config)?
        } else {
            let exp_z = if spatial {
                (unscaled[0] + unscaled[1]) / (2. * Complex::i() * k)
            } else {
                (unscaled[0] / chi[0].sqrt() + unscaled[1] / chi[1].sqrt()) / (2. * Complex::i())
            };
            let mut z = exp_z.ln();
            if strategy == Strategy::Propagation {
                // Stay on the source chart's sheet.
                z.im += std::f64::consts::TAU
                    * ((self.native_coordinate().im - z.im) / std::f64::consts::TAU).round();
            }
            let region = Rect {
                x_min: z.re - radius,
                x_max: z.re + radius,
                y_min: z.im - radius,
                y_max: z.im + radius,
            };
            let bounds =
                ConformalRegion::new(z.re - radius, z.re + radius, z.im - radius, z.im + radius)
                    .map_err(|e| fail(e.to_string()))?;
            let selection = ReferenceSelection::Coordinate {
                reference: z,
                coordinate: prediction,
            };
            if spatial {
                let problem = p::InPlaneProblem::in_plane(
                    stack.clone(),
                    target,
                    provenance.channel(),
                    backend,
                )
                .map_err(|e| fail(e.to_string()))?;
                let domain = problem
                    .domain(bounds, selection, Default::default(), domain_assumption)
                    .map_err(|e| fail(e.to_string()))?;
                one_root(problem.zeros_in(&domain), region)?;
                problem.corrected_point(&domain, z, config)?
            } else {
                let [l, r] = provenance
                    .inner
                    .problem()
                    .constants
                    .ok_or(BranchFailure::InvalidRequest)?;
                let problem = p::SpectralProblem::spectral(
                    l,
                    r,
                    stack.layers_left_to_right().iter().cloned(),
                    target,
                    pol,
                    backend,
                )
                .map_err(|e| fail(e.to_string()))?;
                let domain = problem
                    .domain(bounds, selection, Default::default(), domain_assumption)
                    .map_err(|e| fail(e.to_string()))?;
                one_root(problem.zeros_in(&domain), region)?;
                problem.corrected_point(&domain, z, config)?
            }
        };
        Ok(Self {
            root,
            backend: self.backend(),
            chart: 0,
            candidate: 0,
            enclosure,
            signature: Ok(signature),
        })
    }
}

/// Continue mode `index` of a complete guided basis over strictly monotone
/// control targets (k0 in cm⁻¹ for guided points), as
/// [`ModePoint::continue_with`], with a largest station radius taken from the
/// certified ladder: half the smaller native-chart distance from the mode to
/// its neighbours above and below in `basis`, capped by `settings.radius`. A
/// mode without a neighbour on one side uses the other; a one-mode basis uses
/// `settings.radius`. Crowded stations then shrink further (N5).
///
/// An incomplete basis is refused with [`BranchFailure::InvalidRequest`]: its
/// ladder, and so the distance to the neighbours, is not certified.
pub fn continue_guided_mode<B, E>(
    basis: &GuidedBasis,
    index: usize,
    backend: B,
    targets: &[f64],
    settings: BranchSettings,
) -> Result<BranchTrace, BranchFailure>
where
    B: Backend<p::J, ComplexPlane, Entries = E> + ModalDerivativeBackend + Clone,
    E: ProjectPlaneWaveModeDeterminant<Determinant = PlaneWaveDeterminant<p::J>>,
{
    if !basis.is_complete() || index >= basis.modes.len() {
        return Err(BranchFailure::InvalidRequest);
    }
    // The coupled channel continues isotropic open exteriors only (B2).
    let stack = basis.modes[index].provenance().stack().clone();
    if basis.modes[index].provenance().polarisation().is_none()
        && [stack.left_exterior(), stack.right_exterior()]
            .iter()
            .any(|m| m.scalar().is_none())
    {
        return Err(BranchFailure::InvalidRequest);
    }
    let radius = ladder_radius(basis, index, settings.radius);
    // Guard B: a neighbour closer than the roots can be resolved (spike 2.4 of
    // downstream-integration) cannot be told apart by any station.
    let mode = &basis.modes[index];
    let config = mode.config();
    let z = mode.native_coordinate();
    // The root's precision in its native coordinate, in the station chart's units
    // (β-plane points of the coupled count convert with dz/dβ).
    let precision = config.native_atol.max(config.native_rtol * z.norm())
        * match mode.provenance().coordinate_kind() == CoordinateKind::Conformal {
            true => 1.,
            false => chart_scale(mode).unwrap_or(1.),
        };
    if radius < RESOLUTION_FACTOR * precision {
        return Err(BranchFailure::NeighbourUnresolved {
            radius,
            zeros: 2,
            bounds: Rect {
                x_min: z.re - 2. * radius,
                x_max: z.re + 2. * radius,
                y_min: z.im - 2. * radius,
                y_max: z.im + 2. * radius,
            },
        });
    }
    mode.continue_with(backend, targets, BranchSettings { radius, ..settings })
}

/// A ladder radius below this multiple of the root's native precision is
/// refused: neighbours that close cannot be separated by a station.
pub const RESOLUTION_FACTOR: f64 = 1e3;

/// |dz/dβ| of the in-plane chart z = ln((κ_l + κ_r)/(2ik0)) at a point with
/// isotropic open exteriors: |Σ β/κ| / |κ_l + κ_r|.
fn chart_scale(point: &ModePoint) -> Option<f64> {
    let [l, r] = point.signature().ok().and_then(isotropic_exteriors)?;
    let b = point.physical_coordinate();
    Some(((b / l + b / r).norm() / (l + r).norm()).max(f64::MIN_POSITIVE))
}

/// Half the station-chart distance to the nearer ladder neighbour, capped.
/// Points found on the conformal chart measure it in their native coordinate.
/// Points of the coupled β-plane count (native coordinate β) convert the β
/// distance to the station's chart z = ln((κ_l + κ_r)/(2ik0)): Δz ≈ Δβ |Σ β/κ| /
/// |κ_l + κ_r|.
fn ladder_radius(basis: &GuidedBasis, index: usize, cap: f64) -> f64 {
    let mode = &basis.modes[index];
    let conformal = mode.provenance().coordinate_kind() == CoordinateKind::Conformal;
    let scale = match conformal {
        true => 1.,
        false => chart_scale(mode).unwrap_or(1.),
    };
    let at = |m: &ModePoint| match conformal {
        true => m.native_coordinate(),
        false => m.physical_coordinate(),
    };
    let z = at(mode);
    [index.checked_sub(1), Some(index + 1)]
        .into_iter()
        .flatten()
        .filter_map(|j| basis.modes.get(j))
        .map(|m| 0.5 * scale * (at(m) - z).norm())
        .fold(cap, f64::min)
}
