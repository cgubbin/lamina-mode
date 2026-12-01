//! Projection of tabulated fields: positions or cell edges in metres, E in
//! V/m and H in A/m as little-endian complex128 buffers of shape (n, 3).
use crate::basis::{SolvedBasis, basis_projection_record};
use crate::pair::{ProjectionContext, field_projection_record};
use crate::records as rec;
use crate::solve::{Failure, M_PER_CM, Solved, Z0_OHM, recovery_settings, scalar_only};
use lamina_mode::core::Scatter2;
use lamina_mode::{
    Complex, Reconstruction, TabulatedField, TabulatedProjectionError, basis_projection_tabulated,
    project_guided_tabulated,
};

/// The data of one call, with what its record states.
pub struct TabulatedRequest<'a> {
    pub rule: &'a str,
    /// Positions (point rules) or cell edges (`cell_average`), m.
    pub coordinates_m: &'a [f64],
    pub electric: &'a [u8],
    pub magnetic: &'a [u8],
    pub origin_m: f64,
    pub rank_rtol: f64,
    pub field_id: Option<String>,
}

fn complex(bytes: &[u8], what: &str) -> Result<Vec<[Complex; 3]>, Failure> {
    if !bytes.len().is_multiple_of(48) {
        return Err(Failure::Invalid(format!(
            "{what} must be complex128 of shape (n, 3)"
        )));
    }
    Ok(bytes
        .as_chunks::<48>()
        .0
        .iter()
        .map(|row| {
            std::array::from_fn(|c| {
                let part = |k: usize| {
                    f64::from_le_bytes(row[16 * c + k..16 * c + k + 8].try_into().unwrap())
                };
                Complex::new(part(0), part(8))
            })
        })
        .collect())
}

/// Validated data in core units: coordinates (cm) and samples [E, Z0 H].
struct Data {
    rule: String,
    coordinates_cm: Vec<f64>,
    values: Vec<[Complex; 6]>,
    /// Break points inside the support (m): repeated positions or interior
    /// cell edges.
    breaks_m: Vec<f64>,
    support_m: [f64; 2],
}

impl Data {
    fn new(r: &TabulatedRequest<'_>) -> Result<Self, Failure> {
        let (e, h) = (
            complex(r.electric, "electric")?,
            complex(r.magnetic, "magnetic")?,
        );
        if e.len() != h.len() {
            return Err(Failure::Invalid(format!(
                "{} electric and {} magnetic samples",
                e.len(),
                h.len()
            )));
        }
        let expected = match r.rule {
            "linear" | "quadratic" => r.coordinates_m.len(),
            "cell_average" => r.coordinates_m.len().saturating_sub(1),
            other => {
                return Err(Failure::Invalid(format!(
                    "rule must be \"linear\", \"quadratic\" or \"cell_average\", got {other:?}"
                )));
            }
        };
        if e.len() != expected {
            return Err(Failure::Invalid(format!(
                "{} values for {} {}",
                e.len(),
                r.coordinates_m.len(),
                if r.rule == "cell_average" {
                    "cell edges"
                } else {
                    "positions"
                }
            )));
        }
        let c = r.coordinates_m;
        let (lo, hi) = (
            c.first().copied().unwrap_or(0.),
            c.last().copied().unwrap_or(0.),
        );
        let breaks_m = if r.rule == "cell_average" {
            c.iter().copied().filter(|&x| lo < x && x < hi).collect()
        } else {
            c.windows(2)
                .filter(|w| w[0] == w[1])
                .map(|w| w[0])
                .collect()
        };
        Ok(Self {
            rule: r.rule.to_owned(),
            coordinates_cm: c.iter().map(|z| z / M_PER_CM).collect(),
            values: e
                .iter()
                .zip(&h)
                .map(|(e, h)| {
                    [
                        e[0],
                        e[1],
                        e[2],
                        h[0] * Z0_OHM,
                        h[1] * Z0_OHM,
                        h[2] * Z0_OHM,
                    ]
                })
                .collect(),
            breaks_m,
            support_m: [lo, hi],
        })
    }

    fn field(&self, wavelength_m: f64) -> TabulatedField<'_> {
        let (c, v) = (&self.coordinates_cm[..], &self.values[..]);
        TabulatedField {
            wavelength_cm: wavelength_m / M_PER_CM,
            reconstruction: match self.rule.as_str() {
                "linear" => Reconstruction::Linear {
                    positions_cm: c,
                    values: v,
                },
                "quadratic" => Reconstruction::Quadratic {
                    positions_cm: c,
                    values: v,
                },
                _ => Reconstruction::CellAverage {
                    edges_cm: c,
                    values: v,
                },
            },
        }
    }

    fn context(&self, r: &TabulatedRequest<'_>) -> ProjectionContext {
        ProjectionContext {
            support_m: self.support_m,
            interfaces_m: self.breaks_m.clone(),
            origin_m: r.origin_m,
            rank_rtol: r.rank_rtol,
            field_id: r.field_id.clone(),
            field_sample_count: self.values.len(),
            reconstruction: Some(self.rule.clone()),
        }
    }
}

fn failure(e: TabulatedProjectionError) -> Failure {
    match e {
        TabulatedProjectionError::Invalid(m) => Failure::Invalid(m),
        TabulatedProjectionError::Fields { .. } => Failure::Fields(format!("{e}: {e:?}")),
    }
}

pub fn guided(solved: &Solved, r: TabulatedRequest<'_>) -> Result<rec::FieldProjection, Failure> {
    scalar_only(solved, "a projection")?;
    let data = Data::new(&r)?;
    let request = &solved.record.input.request;
    let projection = project_guided_tabulated(
        &solved.basis,
        r.origin_m / M_PER_CM,
        data.field(request.wavelength_m),
        r.rank_rtol,
        recovery_settings(request),
    )
    .map_err(failure)?;
    Ok(field_projection_record(
        solved,
        &projection,
        data.context(&r),
    ))
}

pub fn modal(
    solved: &SolvedBasis,
    r: TabulatedRequest<'_>,
) -> Result<rec::BasisProjection, Failure> {
    let data = Data::new(&r)?;
    let projection = basis_projection_tabulated(
        &Scatter2::new(),
        &solved.basis,
        r.origin_m / M_PER_CM,
        data.field(solved.record.input.wavelength_m),
        r.rank_rtol,
    )
    .map_err(failure)?;
    Ok(basis_projection_record(
        solved,
        &projection,
        [vec![], vec![]],
        data.context(&r),
    ))
}
