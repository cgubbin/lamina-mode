//! Projection of tabulated fields onto guided and modal bases.
//!
//! The caller declares how its data reconstruct the field F: linear between
//! samples, quadratic over consecutive sample triples, or constant over each
//! cell (cell averages). That reconstruction is integrated against every
//! mode with Gauss–Legendre points in sub-panels no wider than the inverse
//! of the largest local wavenumber, so the mode side is integrated
//! accurately and the projection's representation error is that of the
//! declared reconstruction alone.
//!
//! An interface inside the support must be a duplicated sample position
//! (the first occurrence its -z value, the second its +z value) or a cell
//! edge; otherwise F would be reconstructed across a discontinuity, and the
//! call is refused. Stacks with a PML side are refused. F vanishes outside
//! the support.
use super::basis::{BasisMode, ModalBasis};
use super::integration::{Sample, conjugated, field_scale, samples, unconjugated};
use super::projection::{
    BasisFieldProjection, BasisProjectionSolution, GuidedFieldProjection, GuidedProjectionSolution,
};
use super::*;
use crate::problem::material;
use lamina_core::{ExteriorSampling, FieldSampling, LayerSampling, Scatter2};
use lamina_units::LengthUnit;
use nalgebra::{DMatrix, DVector};
use std::f64::consts::TAU;

/// Tabulated field data, positions and edges in cm in the projection frame,
/// values `[Ex, Ey, Ez, Z0 Hx, Z0 Hy, Z0 Hz]` in V/m.
#[derive(Clone, Copy, Debug)]
pub enum Reconstruction<'a> {
    /// Linear between consecutive samples.
    Linear {
        positions_cm: &'a [f64],
        values: &'a [Sample],
    },
    /// Quadratic through consecutive triples; each run between duplicated
    /// positions must have an even number of intervals.
    Quadratic {
        positions_cm: &'a [f64],
        values: &'a [Sample],
    },
    /// Constant over each cell `[edges_cm[i], edges_cm[i + 1]]`.
    CellAverage {
        edges_cm: &'a [f64],
        values: &'a [Sample],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct TabulatedField<'a> {
    pub wavelength_cm: f64,
    pub reconstruction: Reconstruction<'a>,
}

#[derive(Debug, thiserror::Error)]
pub enum TabulatedProjectionError {
    #[error("invalid tabulated projection: {0}")]
    Invalid(String),
    #[error("field recovery failed for mode {mode}: {message}")]
    Fields { mode: usize, message: String },
}

use TabulatedProjectionError::Invalid;

/// One piece of the reconstruction on `[a, b]`.
enum Piece {
    Linear([f64; 2], [Sample; 2]),
    Quadratic([f64; 3], [Sample; 3]),
    Constant([f64; 2], Sample),
}

impl Piece {
    fn span(&self) -> [f64; 2] {
        match self {
            Self::Linear(z, _) | Self::Constant(z, _) => *z,
            Self::Quadratic(z, _) => [z[0], z[2]],
        }
    }

    fn at(&self, x: f64) -> Sample {
        let mix = |w: &[f64], v: &[Sample]| -> Sample {
            std::array::from_fn(|c| w.iter().zip(v).map(|(w, v)| *w * v[c]).sum())
        };
        match self {
            Self::Constant(_, v) => *v,
            Self::Linear([a, b], v) => {
                let t = (x - a) / (b - a);
                mix(&[1. - t, t], v)
            }
            Self::Quadratic([z0, z1, z2], v) => {
                let l0 = (x - z1) * (x - z2) / ((z0 - z1) * (z0 - z2));
                let l1 = (x - z0) * (x - z2) / ((z1 - z0) * (z1 - z2));
                let l2 = (x - z0) * (x - z1) / ((z2 - z0) * (z2 - z1));
                mix(&[l0, l1, l2], v)
            }
        }
    }
}

/// The reconstruction's pieces and its break points (duplicated positions
/// or cell edges), with the support.
fn pieces(r: &Reconstruction<'_>) -> Result<(Vec<Piece>, Vec<f64>), TabulatedProjectionError> {
    let finite = |v: &[Sample]| {
        v.iter()
            .flatten()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    };
    let points = |z: &[f64], v: &[Sample]| -> Result<Vec<f64>, TabulatedProjectionError> {
        if z.len() != v.len() || z.len() < 2 {
            return Err(Invalid(format!(
                "{} positions for {} values; at least two are needed",
                z.len(),
                v.len()
            )));
        }
        if !z.iter().all(|x| x.is_finite()) || !finite(v) {
            return Err(Invalid("positions and values must be finite".into()));
        }
        let mut breaks = vec![];
        for (i, w) in z.windows(2).enumerate() {
            if w[1] < w[0] {
                return Err(Invalid(format!("positions decrease at index {}", i + 1)));
            }
            if w[1] == w[0] {
                if i > 0 && z[i - 1] == w[0] {
                    return Err(Invalid(format!("position {} occurs more than twice", w[0])));
                }
                breaks.push(w[0]);
            }
        }
        if z[0] == z[z.len() - 1] {
            return Err(Invalid("the support is empty".into()));
        }
        Ok(breaks)
    };
    match *r {
        Reconstruction::Linear {
            positions_cm: z,
            values: v,
        } => {
            let breaks = points(z, v)?;
            let pieces = (0..z.len() - 1)
                .filter(|&i| z[i] < z[i + 1])
                .map(|i| Piece::Linear([z[i], z[i + 1]], [v[i], v[i + 1]]))
                .collect();
            Ok((pieces, breaks))
        }
        Reconstruction::Quadratic {
            positions_cm: z,
            values: v,
        } => {
            let breaks = points(z, v)?;
            let mut pieces = vec![];
            let mut start = 0;
            while start < z.len() {
                let mut end = start;
                while end + 1 < z.len() && z[end + 1] > z[end] {
                    end += 1;
                }
                let intervals = end - start;
                if intervals % 2 == 1 {
                    return Err(Invalid(format!(
                        "quadratic run [{}, {}] has an odd number ({intervals}) of intervals",
                        z[start], z[end]
                    )));
                }
                for i in (start..end).step_by(2) {
                    pieces.push(Piece::Quadratic(
                        [z[i], z[i + 1], z[i + 2]],
                        [v[i], v[i + 1], v[i + 2]],
                    ));
                }
                start = end + 1;
            }
            Ok((pieces, breaks))
        }
        Reconstruction::CellAverage {
            edges_cm: e,
            values: v,
        } => {
            if e.len() < 2 || v.len() + 1 != e.len() {
                return Err(Invalid(format!(
                    "{} cell edges for {} cell values",
                    e.len(),
                    v.len()
                )));
            }
            if !e.iter().all(|x| x.is_finite()) || !finite(v) {
                return Err(Invalid("edges and values must be finite".into()));
            }
            if let Some(i) = e.windows(2).position(|w| w[1] <= w[0]) {
                return Err(Invalid(format!(
                    "cell edges must increase, at index {}",
                    i + 1
                )));
            }
            let pieces = (0..v.len())
                .map(|i| Piece::Constant([e[i], e[i + 1]], v[i]))
                .collect();
            Ok((pieces, e.to_vec()))
        }
    }
}

/// Gauss–Legendre nodes and weights on [-1, 1], eight points.
const GL8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
    (-0.796_666_477_413_626_7, 0.222_381_034_453_374_47),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_47),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// Interface positions (cm, projection frame) and the sampling of nodes.
struct Frame {
    origin: f64,
    interfaces: Vec<f64>,
}

impl Frame {
    fn new(stack: &ModeStack, origin: f64) -> Self {
        let mut interfaces = vec![origin];
        for layer in stack.iter() {
            interfaces.push(interfaces.last().unwrap() + layer.thickness().as_centimetres());
        }
        Self { origin, interfaces }
    }

    /// Core sampling of positions strictly inside regions, in order.
    fn sampling(&self, nodes: &[f64]) -> FieldSampling<f64> {
        #[derive(PartialEq, Clone, Copy)]
        enum Region {
            Left,
            Layer(usize),
            Right,
        }
        let last = *self.interfaces.last().unwrap();
        let mut runs: Vec<(Region, Vec<f64>)> = vec![];
        for &z in nodes {
            let (region, offset) = if z < self.origin {
                (Region::Left, self.origin - z)
            } else if z >= last {
                (Region::Right, z - last)
            } else {
                let i = self.interfaces.partition_point(|&x| x <= z) - 1;
                (Region::Layer(i), z - self.interfaces[i])
            };
            match runs.last_mut() {
                Some((r, o)) if *r == region => o.push(offset),
                _ => runs.push((region, vec![offset])),
            }
        }
        let unit = LengthUnit::Centimetre;
        runs.into_iter()
            .fold(FieldSampling::new(), |s, (region, o)| match region {
                Region::Left => s.left_exterior(ExteriorSampling::distances_in(o, unit)),
                Region::Layer(i) => s.layer(i, LayerSampling::offsets_in(o, unit)),
                Region::Right => s.right_exterior(ExteriorSampling::distances_in(o, unit)),
            })
    }
}

/// Quadrature of the reconstruction: nodes, weights (cm) and F at each node.
struct Nodes {
    z: Vec<f64>,
    w: Vec<f64>,
    f: Vec<Sample>,
    support: [f64; 2],
    breaks: Vec<f64>,
}

/// Check the data against the stack and build the quadrature. `wavenumber`
/// bounds the local wavenumber of every mode (cm⁻¹).
fn nodes(
    field: &TabulatedField<'_>,
    stack: &ModeStack,
    frame: &Frame,
    wavelength_cm: f64,
    wavenumber: f64,
) -> Result<Nodes, TabulatedProjectionError> {
    if !(field.wavelength_cm.is_finite()
        && (field.wavelength_cm - wavelength_cm).abs() <= 1e-12 * wavelength_cm)
    {
        return Err(Invalid(format!(
            "the field's wavelength {} cm is not the basis's {wavelength_cm} cm",
            field.wavelength_cm
        )));
    }
    let walls = crate::problem::walls(stack)
        .map_err(|side| Invalid(format!("the {side:?} side is closed by a PML")))?;
    let (pieces, breaks) = pieces(&field.reconstruction)?;
    let lo = pieces[0].span()[0];
    let hi = pieces[pieces.len() - 1].span()[1];
    let last = *frame.interfaces.last().unwrap();
    if let Some((_, gap)) = walls[0]
        && lo < frame.origin - gap * (1. + 1e-12)
    {
        return Err(Invalid(format!(
            "the support starts beyond the left wall at {lo} cm"
        )));
    }
    if let Some((_, gap)) = walls[1]
        && hi > last + gap * (1. + 1e-12)
    {
        return Err(Invalid(format!(
            "the support ends beyond the right wall at {hi} cm"
        )));
    }
    let tol = 1e-12 * (hi - lo).max(1e-300);
    for &x in &frame.interfaces {
        if lo + tol < x && x < hi - tol && !breaks.iter().any(|b| (b - x).abs() <= tol) {
            return Err(Invalid(format!(
                "the interface at {x} cm lies inside the support but is not a duplicated \
                 position or cell edge"
            )));
        }
    }
    let (mut z, mut w, mut f) = (vec![], vec![], vec![]);
    for piece in &pieces {
        let [a, b] = piece.span();
        let panels = ((b - a) * wavenumber).ceil().max(1.) as usize;
        let h = (b - a) / panels as f64;
        for p in 0..panels {
            let mid = a + h * (p as f64 + 0.5);
            for &(x, weight) in &GL8 {
                let node = mid + 0.5 * h * x;
                z.push(node);
                w.push(0.5 * h * weight);
                f.push(piece.at(node));
            }
        }
    }
    Ok(Nodes {
        z,
        w,
        f,
        support: [lo, hi],
        breaks,
    })
}

/// An upper bound on the local wavenumber |q| ≤ k0 √(max |εμ|) + |β| (cm⁻¹).
fn wavenumber(stack: &ModeStack, k0: f64, beta: f64) -> Result<f64, TabulatedProjectionError> {
    let mut index: f64 = 1.;
    for (region, m) in material::regions(stack) {
        let [values, _] = material::full_tensors(region, m, Complex::new(k0, 0.))
            .map_err(|_| Invalid(format!("material of {region:?} unavailable")))?;
        let peak = |t: &[[Complex; 3]; 3]| t.iter().flatten().map(|v| v.norm()).fold(0., f64::max);
        index = index.max((peak(&values[0]) * peak(&values[1])).sqrt());
    }
    Ok(k0 * index + beta)
}

/// Numerical rank, singular values and, at full rank, the solution with its
/// condition number.
type Solved = (usize, Vec<f64>, Option<(DVector<Complex>, f64)>);

fn solve(gram: &DMatrix<Complex>, rhs: &DVector<Complex>, rank_rtol: f64) -> Solved {
    let n = gram.nrows();
    let svd = gram.clone().svd(true, true);
    let largest = svd.singular_values[0];
    let threshold = rank_rtol * largest;
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&s| s > threshold)
        .count();
    let solution = (rank == n)
        .then(|| svd.solve(rhs, threshold).ok())
        .flatten()
        .map(|a| (a, largest / svd.singular_values[n - 1]));
    (rank, svd.singular_values.as_slice().to_vec(), solution)
}

/// Project tabulated data onto a complete guided basis whose first
/// interface lies at `origin_cm`, under the power pairing: the record of
/// [`project_guided_field`] with `quadrature_change_w_per_m` zero.
pub fn project_guided_tabulated(
    basis: &GuidedBasis,
    origin_cm: f64,
    field: TabulatedField<'_>,
    rank_rtol: f64,
    settings: FieldRecoverySettings,
) -> Result<GuidedFieldProjection, TabulatedProjectionError> {
    if !basis.is_complete() || basis.modes.is_empty() {
        return Err(Invalid("the basis must be complete and nonempty".into()));
    }
    if !origin_cm.is_finite() || !(0. < rank_rtol && rank_rtol < 1.) {
        return Err(Invalid(
            "origin must be finite and 0 < rank_rtol < 1".into(),
        ));
    }
    let backend = Scatter2::new();
    let provenance = basis.modes[0].provenance();
    let stack = provenance.stack();
    let wavelength = basis.request.wavelength.as_centimetres();
    let k0 = TAU / wavelength;
    let beta = basis
        .modes
        .iter()
        .map(|m| m.physical_coordinate().norm())
        .fold(0., f64::max);
    let frame = Frame::new(stack, origin_cm);
    let nodes = nodes(
        &field,
        stack,
        &frame,
        wavelength,
        wavenumber(stack, k0, beta)?,
    )?;
    let sampling = frame.sampling(&nodes.z);
    let n = basis.modes.len();
    let mut gram = DMatrix::zeros(n, n);
    let mut rhs = DVector::zeros(n);
    for (i, mode) in basis.modes.iter().enumerate() {
        for j in i..n {
            let overlap = guided_power_overlap_with(
                &backend,
                [&basis.modes[j], mode],
                GuidedOverlapRegistration {
                    origins_cm: [origin_cm; 2],
                },
                settings,
            )
            .map_err(|e| TabulatedProjectionError::Fields {
                mode: i,
                message: e.to_string(),
            })?
            .power_w_per_m;
            gram[(i, j)] = overlap;
            gram[(j, i)] = overlap.conj();
        }
        let profile = mode
            .guided_power_profile_with(backend, &sampling, settings)
            .map_err(|e| TabulatedProjectionError::Fields {
                mode: i,
                message: e.to_string(),
            })?;
        let modal = samples(&profile.fields);
        rhs[i] = (0..nodes.z.len())
            .map(|p| nodes.w[p] * conjugated(&nodes.f[p], &modal[p]))
            .sum();
    }
    let (rank, singular_values, solution) = solve(&gram, &rhs, rank_rtol);
    Ok(GuidedFieldProjection {
        modes: basis.modes.clone(),
        origin_cm,
        solution: solution.map(
            |(coefficients, condition_number)| GuidedProjectionSolution {
                residual_w_per_m: (&gram * &coefficients - &rhs).norm(),
                condition_number,
                coefficients,
            },
        ),
        gram,
        right_hand_side: rhs,
        rank,
        singular_values,
        quadrature_change_w_per_m: 0.,
    })
}

/// Expand tabulated data in the normalised modes of `basis`, whose first
/// interface lies at `origin_cm`, under the unconjugated pairing: the
/// record of [`basis_projection_with`]. The Gram matrix is formed in closed
/// form; field and residual scales are over the support. Leaky modes (whose
/// exterior integrals do not exist) are refused.
pub fn basis_projection_tabulated<B: lamina_core::ModalFieldBackend<Region> + Clone>(
    backend: &B,
    basis: &ModalBasis,
    origin_cm: f64,
    field: TabulatedField<'_>,
    rank_rtol: f64,
) -> Result<BasisFieldProjection, TabulatedProjectionError> {
    let modes: Vec<(usize, &BasisMode)> = basis
        .modes
        .iter()
        .enumerate()
        .filter(|(_, m)| m.is_normalised())
        .collect();
    if modes.is_empty() {
        return Err(Invalid("the basis has no normalised mode".into()));
    }
    if !origin_cm.is_finite() || !(0. < rank_rtol && rank_rtol < 1.) {
        return Err(Invalid(
            "origin must be finite and 0 < rank_rtol < 1".into(),
        ));
    }
    let wavelength = basis.request.wavelength.as_centimetres();
    let k0 = TAU / wavelength;
    let beta = modes
        .iter()
        .map(|(_, m)| m.point.physical_coordinate().norm())
        .fold(0., f64::max);
    let frame = Frame::new(&basis.stack, origin_cm);
    let nodes = nodes(
        &field,
        &basis.stack,
        &frame,
        wavelength,
        wavenumber(&basis.stack, k0, beta)?,
    )?;
    let sampling = frame.sampling(&nodes.z);
    let n = modes.len();
    let closed = Scatter2::new();
    let mut gram = DMatrix::zeros(n, n);
    let mut fields = Vec::with_capacity(n);
    for (i, (index, mode)) in modes.iter().enumerate() {
        for (j, (_, other)) in modes.iter().enumerate() {
            let cross = mode
                .field_integrals_with(other, &closed, &[FieldForm::Cross])
                .map_err(|e| Invalid(format!("mode {index}: {e}")))?;
            // ⟨f_i, f_j⟩ = ¼ ∫ (E_i × H_j + E_j × H_i) · x̂ = ½ (Cross_ij + Cross_ji).
            gram[(i, j)] += 0.5 * cross.values[0].iter().sum::<Complex>();
            gram[(j, i)] += 0.5 * cross.values[0].iter().sum::<Complex>();
        }
        fields.push(
            mode.fields_with(backend.clone(), &sampling, basis.request.recovery)
                .map_err(|e| TabulatedProjectionError::Fields {
                    mode: *index,
                    message: e.to_string(),
                })?,
        );
    }
    let rhs = DVector::from_iterator(
        n,
        fields.iter().map(|f| {
            (0..nodes.z.len())
                .map(|p| nodes.w[p] * unconjugated(&f[p], &nodes.f[p]))
                .sum::<Complex>()
        }),
    );
    let scale = |values: &dyn Fn(usize) -> Sample| -> f64 {
        (0..nodes.z.len())
            .map(|p| nodes.w[p] * field_scale(&values(p)).re)
            .sum()
    };
    let field_scale_w_per_m = scale(&|p| nodes.f[p]);
    let (rank, singular_values, solution) = solve(&gram, &rhs, rank_rtol);
    let gram_defect = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| (gram[(i, j)] - if i == j { Complex::ONE } else { Complex::ZERO }).norm())
        .fold(0., f64::max);
    let solution = solution.map(|(coefficients, condition_number)| {
        let residual_scale_w_per_m = scale(&|p| {
            std::array::from_fn(|c| {
                nodes.f[p][c]
                    - (0..n)
                        .map(|m| coefficients[m] * fields[m][p][c])
                        .sum::<Complex>()
            })
        });
        BasisProjectionSolution {
            equation_residual_w_per_m: (&gram * &coefficients - &rhs).norm(),
            condition_number,
            relative_residual: (field_scale_w_per_m > 0.)
                .then(|| (residual_scale_w_per_m / field_scale_w_per_m).sqrt()),
            residual_scale_w_per_m,
            coefficients,
        }
    });
    let mut partition_cm: Vec<f64> = nodes
        .breaks
        .iter()
        .copied()
        .chain(nodes.support)
        .chain(
            frame
                .interfaces
                .iter()
                .copied()
                .filter(|&x| nodes.support[0] < x && x < nodes.support[1]),
        )
        .collect();
    partition_cm.sort_by(f64::total_cmp);
    partition_cm.dedup();
    Ok(BasisFieldProjection {
        origin_cm,
        modes: modes.iter().map(|(i, _)| *i).collect(),
        gram,
        right_hand_side: rhs,
        rank,
        singular_values,
        gram_defect,
        partition_cm,
        sample_count: nodes.z.len(),
        quadrature_change_w_per_m: 0.,
        field_scale_w_per_m,
        residual_includes_continuum: basis.scope == BasisScope::DiscreteWithoutContinuum,
        solution,
        status: basis.status,
        scope: basis.scope,
    })
}
