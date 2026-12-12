//! Explicit physical-coordinate finishing. Original modal points stay immutable.
use super::*;
use crate::problem::material as m;
use lamina_core::{
    Channel, ModeJet1, Polarisation, ScalarAlgebra, ScalarRatioError, SeedJet,
    propagate_scalar_ratio,
};
use lamina_units::Length;
use ndarray::{Ix0, arr0};
type J = ModeJet1<Complex, Ix0>;

#[derive(Clone, Copy, Debug)]
pub struct PhysicalBetaRefinementSettings {
    pub accuracy: BetaAccuracySettings,
    pub max_updates: usize,
    /// Optional coordinate measured from the first interface, in caller units.
    pub matching_coordinate: Option<Length<f64>>,
}
impl Default for PhysicalBetaRefinementSettings {
    fn default() -> Self {
        Self {
            accuracy: Default::default(),
            max_updates: 16,
            matching_coordinate: None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct PhysicalBetaRun {
    pub matching_coordinate_cm: f64,
    pub beta_per_cm: Complex,
    pub residual_per_cm: Complex,
    pub beta_derivative: Complex,
    pub last_correction_per_cm: Complex,
    pub denominator_condition: f64,
    pub updates: usize,
    pub evaluations: usize,
}
#[derive(Clone, Debug)]
pub struct PhysicalBetaRefinement {
    pub original: ModePoint,
    pub beta_per_cm: Complex,
    pub k0_per_cm: f64,
    pub polarisation: Polarisation,
    /// Positive lossless material and two decaying exteriors imply a real guided root.
    pub real_axis_enforced: bool,
    pub channel_evaluations: usize,
    pub real: ComponentAccuracy,
    pub imaginary: ComponentAccuracy,
    pub settings: PhysicalBetaRefinementSettings,
    pub local_assumption: LocalAnalyticityAssumption,
    pub runs: [PhysicalBetaRun; 2],
}
#[derive(Debug, thiserror::Error)]
pub enum PhysicalBetaRefinementError {
    #[error("physical beta refinement settings are invalid")]
    InvalidSettings,
    #[error(
        "requires an open fixed-frequency stack with finite lossless isotropic constitutive values"
    )]
    Unsupported,
    #[error("the retained branch or local physical patch is unavailable")]
    Branch,
    #[error("the scalar channel of the coupled point is ambiguous")]
    AmbiguousChannel,
    #[error("no eligible finite-layer matching location is available")]
    MatchingLocation,
    #[error("scalar state matching failed")]
    Matching(#[from] ScalarRatioError),
    #[error("the physical matching derivative is zero or nonfinite")]
    Derivative,
    #[error("refinement left its source enclosure or local sheet")]
    OutsidePatch,
    #[error("physical refinement exhausted its update budget")]
    NonConverged { last: Box<PhysicalBetaRun> },
    #[error("physical matching failed at {beta_per_cm} cm^-1 after {updates} updates: {cause}")]
    DuringRun {
        beta_per_cm: Complex,
        matching_coordinate_cm: f64,
        updates: usize,
        evaluations: usize,
        last: Option<Box<PhysicalBetaRun>>,
        #[source]
        cause: Box<PhysicalBetaRefinementError>,
    },
    #[error("independent matching-location check failed: {cause}")]
    CrossCheck {
        first: Box<PhysicalBetaRun>,
        #[source]
        cause: Box<PhysicalBetaRefinementError>,
    },
    #[error("the requested component accuracy is unresolved")]
    Unresolved { result: Box<PhysicalBetaRefinement> },
    #[error(
        "the imaginary component is outside the supported normal range without a real-axis constraint"
    )]
    ComponentRange { beta_per_cm: Complex },
    #[error("physical refinement evidence is nonfinite")]
    NonFiniteEvidence,
}
#[derive(Debug, thiserror::Error)]
#[error("physical beta refinement failed: {cause}")]
pub struct PhysicalBetaRefinementFailure {
    pub original: ModePoint,
    pub settings: PhysicalBetaRefinementSettings,
    #[source]
    pub cause: PhysicalBetaRefinementError,
}
fn constant(z: Complex) -> J {
    <J as SeedJet>::constant(arr0(z))
}
fn seed(z: Complex) -> J {
    J::variable(arr0(z), 0).expect("one derivative slot")
}
fn value(j: &J) -> Complex {
    j.value()[()]
}
struct Context<'a> {
    point: &'a ModePoint,
    k: f64,
    materials: Vec<[f64; 2]>,
    thickness: Vec<f64>,
    references: [Complex; 2],
}
impl<'a> Context<'a> {
    fn new(point: &'a ModePoint) -> Result<Self, PhysicalBetaRefinementError> {
        use PhysicalBetaRefinementError::*;
        let signature = point.signature().map_err(|_| Branch)?;
        let provenance = point.provenance();
        if !matches!(provenance.direction(), SearchCoordinate::InPlane { .. })
            || !provenance.stack().is_open()
            || provenance.stack().is_empty()
            || signature.k0.im != 0.0
            || signature.k0.re <= 0.0
            || signature.k_parallel.re == 0.0
            || signature.k_parallel.im.abs() > 1e-3 * signature.k_parallel.re.abs()
        {
            return Err(Unsupported);
        }
        let mut materials = Vec::new();
        for (id, material) in m::regions(provenance.stack()) {
            let [tensors, _] =
                m::full_tensors(id, material, signature.k0).map_err(|_| Unsupported)?;
            let mut pair = [0.; 2];
            for (index, t) in tensors.iter().enumerate() {
                let d = t[0][0];
                if d.im != 0.0 || !d.re.is_finite() || d.re == 0.0 {
                    return Err(Unsupported);
                }
                for (i, row) in t.iter().enumerate() {
                    for (j, &entry) in row.iter().enumerate() {
                        if entry != if i == j { d } else { Complex::ZERO } {
                            return Err(Unsupported);
                        }
                    }
                }
                pair[index] = d.re;
            }
            materials.push(pair);
        }
        let mut references = [Complex::ZERO; 2];
        for (side, scalar) in [signature.left, signature.right].into_iter().enumerate() {
            references[side] = if let Some(root) = scalar {
                root
            } else {
                let pair = signature.pairs[side].ok_or(Branch)?;
                if (pair[0] - pair[1]).norm()
                    > LocalDerivativeSettings::default().branch_relation_rtol
                        * pair[0].norm().max(f64::MIN_POSITIVE)
                {
                    return Err(Unsupported);
                }
                pair[0]
            };
        }
        let out = Self {
            point,
            k: signature.k0.re,
            materials,
            thickness: provenance
                .stack()
                .iter()
                .map(|l| l.thickness().as_centimetres())
                .collect(),
            references,
        };
        out.roots(point.physical_coordinate())?;
        Ok(out)
    }
    fn real_axis(&self) -> bool {
        let b = self.point.physical_coordinate().re;
        self.materials.iter().all(|p| p[0] > 0.0 && p[1] > 0.0)
            && [0, self.materials.len() - 1]
                .into_iter()
                .enumerate()
                .all(|(side, i)| {
                    let [e, u] = self.materials[i];
                    e * u * self.k * self.k - b * b < -1e-8 * self.k * self.k
                        && self.references[side].im > 0.0
                })
    }
    fn roots(&self, beta: Complex) -> Result<[J; 2], PhysicalBetaRefinementError> {
        use PhysicalBetaRefinementError::*;
        let b = seed(beta);
        let mut roots = Vec::new();
        for (i, region) in [0, self.materials.len() - 1].into_iter().enumerate() {
            let [e, u] = self.materials[region];
            let q = constant((e * u * self.k * self.k).into()).subtract(&b.square());
            let reference = self.references[i];
            let qscale = value(&q)
                .norm()
                .max(reference.norm_sqr())
                .max(f64::MIN_POSITIVE);
            if reference.norm() <= 1e-8 * self.k
                || (reference * reference - value(&q)).norm() > 0.3 * qscale
            {
                return Err(Branch);
            }
            // Continue from the retained radiation sector. Factoring out i
            // keeps a real evanescent root exactly imaginary on the real axis,
            // rather than introducing cos(pi/2) noise from a polar square root.
            let source_beta = self.point.physical_coordinate().re;
            let mut root = if e * u * self.k * self.k - source_beta * source_beta < 0.0 {
                q.negate().sqrt().scale(Complex::I)
            } else {
                q.sqrt()
            };
            if (value(&root) - reference).norm() > (-value(&root) - reference).norm() {
                root = root.negate();
            }
            if (value(&root) - reference).norm() > 0.25 * reference.norm() {
                return Err(OutsidePatch);
            }
            roots.push(root);
        }
        Ok([roots.remove(0), roots.remove(0)])
    }
    fn in_patch(&self, beta: Complex) -> bool {
        if !beta.re.is_finite()
            || !beta.im.is_finite()
            || (beta - self.point.physical_coordinate()).norm()
                > 1e-4 * self.point.physical_coordinate().norm().max(self.k)
        {
            return false;
        }
        let provenance = self.point.provenance();
        let native = match provenance.coordinate_kind() {
            CoordinateKind::Wavenumber => beta,
            CoordinateKind::Conformal => {
                let roots = match self.roots(beta) {
                    Ok(r) => r,
                    Err(_) => return false,
                };
                let ez = (value(&roots[0]) + value(&roots[1])) / (2.0 * Complex::I * self.k);
                if ez.norm() == 0.0 {
                    return false;
                }
                let mut z = ez.ln();
                z.im += std::f64::consts::TAU
                    * ((self.point.native_coordinate().im - z.im) / std::f64::consts::TAU).round();
                z
            }
            _ => return false,
        };
        let r = self.point.enclosure();
        let d: argloc::Rect<f64> = match provenance.requested_bounds().try_into() {
            Ok(d) => d,
            Err(_) => return false,
        };
        native.re >= r.x_min
            && native.re <= r.x_max
            && native.im >= r.y_min
            && native.im <= r.y_max
            && native.re >= d.x_min
            && native.re <= d.x_max
            && native.im >= d.y_min
            && native.im <= d.y_max
    }
    fn locations(
        &self,
        requested: Option<Length<f64>>,
    ) -> Result<[f64; 2], PhysicalBetaRefinementError> {
        let mut z = 0.0;
        let beta = self.point.physical_coordinate();
        for (i, &d) in self.thickness.iter().enumerate() {
            let [e, u] = self.materials[i + 1];
            let q = e * u * self.k * self.k - beta.re * beta.re;
            let x = requested
                .map(|v| v.as_centimetres())
                .unwrap_or(z + 0.37 * d);
            if x.is_finite() && x > z && x < z + d && q > 1e-8 * self.k * self.k {
                let other = z + if (x - z) / d < 0.6 { 0.8 * d } else { 0.2 * d };
                return Ok([x, other]);
            }
            z += d;
        }
        Err(PhysicalBetaRefinementError::MatchingLocation)
    }
    fn evaluate(
        &self,
        beta: Complex,
        at: f64,
        pol: Polarisation,
    ) -> Result<(Complex, Complex, f64), PhysicalBetaRefinementError> {
        let b = seed(beta);
        let b2 = b.square();
        let roots = self.roots(beta)?;
        let f = |r: usize| {
            self.materials[r][if pol == Polarisation::TransverseElectric {
                1
            } else {
                0
            }]
        };
        let mut left = roots[0].scale(-Complex::I / f(0));
        let mut right = roots[1].scale(Complex::I / f(self.materials.len() - 1));
        let mut margin = 1.0_f64;
        let mut advance = |y: J, i: usize, d: f64| -> Result<J, PhysicalBetaRefinementError> {
            if d == 0.0 {
                return Ok(y);
            }
            let [e, u] = self.materials[i + 1];
            let q = constant((e * u * self.k * self.k).into()).subtract(&b2);
            if value(&q).norm() < 1e-8 * self.k * self.k {
                return Err(PhysicalBetaRefinementError::Unsupported);
            }
            let step = propagate_scalar_ratio(
                &y,
                &q,
                &constant(f(i + 1).into()),
                &constant(d.into()),
                Default::default(),
            )?;
            margin = margin.min(step.denominator_condition);
            Ok(step.ratio)
        };
        let mut z = 0.0;
        for (i, &d) in self.thickness.iter().enumerate() {
            let length = (at - z).clamp(0.0, d);
            if length > 0.0 {
                left = advance(left, i, length)?;
            }
            z += d;
        }
        let mut z = self.thickness.iter().sum::<f64>();
        for (i, &d) in self.thickness.iter().enumerate().rev() {
            let length = (z - at).clamp(0.0, d);
            if length > 0.0 {
                right = advance(right, i, -length)?;
            }
            z -= d;
        }
        let result = left.subtract(&right);
        let derivative = result.first()[()];
        if !result.all_finite() || derivative.norm() == 0.0 {
            return Err(PhysicalBetaRefinementError::Derivative);
        }
        Ok((value(&result), derivative, margin))
    }
    fn run(
        &self,
        at: f64,
        pol: Polarisation,
        settings: PhysicalBetaRefinementSettings,
    ) -> Result<PhysicalBetaRun, PhysicalBetaRefinementError> {
        let mut beta = self.point.physical_coordinate();
        if self.real_axis() {
            beta.im = 0.0;
        }
        if !self.in_patch(beta) {
            return Err(PhysicalBetaRefinementError::OutsidePatch);
        }
        let mut margin = 1.0_f64;
        let mut last: Option<PhysicalBetaRun> = None;
        for updates in 0..=settings.max_updates {
            let (f, df, m) = self.evaluate(beta, at, pol).map_err(|cause| {
                PhysicalBetaRefinementError::DuringRun {
                    beta_per_cm: beta,
                    matching_coordinate_cm: at,
                    updates,
                    evaluations: updates + 1,
                    last: last.clone().map(Box::new),
                    cause: Box::new(cause),
                }
            })?;
            margin = margin.min(m);
            let correction = f / df;
            let real_floor = 64.0 * f64::EPSILON * beta.re.abs().max(self.k);
            let imag_floor =
                64.0 * f64::EPSILON * beta.im.abs() + df.im.abs() / df.norm() * real_floor;
            let imag_limit = settings.accuracy.absolute_tolerance_per_cm
                + settings.accuracy.relative_tolerance * beta.im.abs();
            if updates > 0
                && correction.re.abs() <= real_floor
                && correction.im.abs().max(imag_floor) <= imag_limit
            {
                return Ok(PhysicalBetaRun {
                    matching_coordinate_cm: at,
                    beta_per_cm: beta,
                    residual_per_cm: f,
                    beta_derivative: df,
                    last_correction_per_cm: correction,
                    denominator_condition: margin,
                    updates,
                    evaluations: updates + 1,
                });
            }
            if updates == settings.max_updates {
                return Err(PhysicalBetaRefinementError::NonConverged {
                    last: Box::new(PhysicalBetaRun {
                        matching_coordinate_cm: at,
                        beta_per_cm: beta,
                        residual_per_cm: f,
                        beta_derivative: df,
                        last_correction_per_cm: correction,
                        denominator_condition: margin,
                        updates,
                        evaluations: updates + 1,
                    }),
                });
            }
            let run = PhysicalBetaRun {
                matching_coordinate_cm: at,
                beta_per_cm: beta,
                residual_per_cm: f,
                beta_derivative: df,
                last_correction_per_cm: correction,
                denominator_condition: margin,
                updates,
                evaluations: updates + 1,
            };
            let mut step = correction;
            let mut next = None;
            for _ in 0..12 {
                let proposal = beta - step;
                if self.in_patch(proposal) {
                    next = Some(proposal);
                    break;
                }
                step *= 0.5;
            }
            beta = next.ok_or_else(|| PhysicalBetaRefinementError::DuringRun {
                beta_per_cm: beta - correction,
                matching_coordinate_cm: at,
                updates,
                evaluations: updates + 1,
                last: Some(Box::new(run.clone())),
                cause: Box::new(PhysicalBetaRefinementError::OutsidePatch),
            })?;
            last = Some(run);
        }
        unreachable!("bounded loop returns a convergence or budget outcome")
    }
}
impl ModePoint {
    /// Explicitly refine a supported physical beta; this never mutates the source point.
    /// The component indicators include matching-plane agreement and are not bounds.
    pub fn refine_beta_with(
        &self,
        local_assumption: LocalAnalyticityAssumption,
        settings: PhysicalBetaRefinementSettings,
    ) -> Result<PhysicalBetaRefinement, Box<PhysicalBetaRefinementFailure>> {
        self.finish_beta(local_assumption, settings)
            .map_err(|cause| {
                Box::new(PhysicalBetaRefinementFailure {
                    original: self.clone(),
                    settings,
                    cause,
                })
            })
    }
    fn finish_beta(
        &self,
        local_assumption: LocalAnalyticityAssumption,
        settings: PhysicalBetaRefinementSettings,
    ) -> Result<PhysicalBetaRefinement, PhysicalBetaRefinementError> {
        use PhysicalBetaRefinementError::*;
        let accuracy = settings.accuracy;
        if settings.max_updates < 2
            || settings.max_updates > 256
            || !accuracy.relative_tolerance.is_finite()
            || accuracy.relative_tolerance < 0.0
            || !accuracy.absolute_tolerance_per_cm.is_finite()
            || accuracy.absolute_tolerance_per_cm < 0.0
            || settings
                .matching_coordinate
                .is_some_and(|z| !z.as_centimetres().is_finite())
        {
            return Err(InvalidSettings);
        }
        let context = Context::new(self)?;
        let locations = context.locations(settings.matching_coordinate)?;
        let pol = match self.provenance().channel() {
            Channel::TransverseElectric => Polarisation::TransverseElectric,
            Channel::TransverseMagnetic => Polarisation::TransverseMagnetic,
            Channel::Coupled => {
                let corrections = [
                    Polarisation::TransverseElectric,
                    Polarisation::TransverseMagnetic,
                ]
                .map(|p| {
                    context
                        .evaluate(self.physical_coordinate(), locations[0], p)
                        .map(|(f, d, _)| (f / d).norm())
                });
                let a = corrections[0].as_ref().map_err(|_| AmbiguousChannel)?;
                let b = corrections[1].as_ref().map_err(|_| AmbiguousChannel)?;
                if *a < 1e-6 * context.k && *b > 100.0 * (*a).max(64.0 * f64::EPSILON * context.k) {
                    Polarisation::TransverseElectric
                } else if *b < 1e-6 * context.k
                    && *a > 100.0 * (*b).max(64.0 * f64::EPSILON * context.k)
                {
                    Polarisation::TransverseMagnetic
                } else {
                    return Err(AmbiguousChannel);
                }
            }
        };
        let first = context.run(locations[0], pol, settings)?;
        let second = context
            .run(locations[1], pol, settings)
            .map_err(|cause| CrossCheck {
                first: Box::new(first.clone()),
                cause: Box::new(cause),
            })?;
        let runs = [first, second];
        let beta = runs[0].beta_per_cm;
        if !context.real_axis() && beta.im.abs() < f64::MIN_POSITIVE {
            return Err(ComponentRange { beta_per_cm: beta });
        }
        let real_floor = 64.0 * f64::EPSILON * beta.re.abs().max(context.k);
        let cross = runs[0].beta_per_cm - runs[1].beta_per_cm;
        let real_error = runs
            .iter()
            .map(|r| r.last_correction_per_cm.re.abs())
            .fold(real_floor.max(cross.re.abs()), f64::max);
        let imag_error = runs
            .iter()
            .map(|r| {
                r.last_correction_per_cm
                    .im
                    .abs()
                    .max(r.beta_derivative.im.abs() / r.beta_derivative.norm() * real_floor)
            })
            .fold(
                (64.0 * f64::EPSILON * beta.im.abs()).max(cross.im.abs()),
                f64::max,
            );
        let real = super::beta_accuracy::component(beta.re, real_error, accuracy)
            .map_err(|_| NonFiniteEvidence)?;
        let imaginary = super::beta_accuracy::component(beta.im, imag_error, accuracy)
            .map_err(|_| NonFiniteEvidence)?;
        let result = PhysicalBetaRefinement {
            original: self.clone(),
            beta_per_cm: beta,
            k0_per_cm: context.k,
            polarisation: pol,
            real_axis_enforced: context.real_axis(),
            channel_evaluations: if self.provenance().channel() == Channel::Coupled {
                2
            } else {
                0
            },
            real,
            imaginary,
            settings,
            local_assumption,
            runs,
        };
        if result.real.require_value().is_err() || result.imaginary.require_value().is_err() {
            return Err(Unresolved {
                result: Box::new(result),
            });
        }
        Ok(result)
    }
}
