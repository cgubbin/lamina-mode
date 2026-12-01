//! Closed-form integrals of quadratic forms of two modes' fields, region by
//! region: left exterior, each layer, right exterior.
//!
//! The six components are `f = (E_x, E_y, E_z, Z₀H_x, Z₀H_y, Z₀H_z)` in V/m,
//! with z the stratification axis and x the propagation direction. Values
//! are per metre of invariant width (y). The first operand is the conjugated
//! one of a Hermitian form. Integrals are exact over finite layers and
//! decaying exteriors, through lamina-core's closed-form modal forms; nothing
//! is sampled.
//!
//! A unit-power profile from [`ModePoint::guided_power_profile_with`] is
//! integrated by passing `settings.amplitude * normalization.scale` as that
//! mode's amplitude.
use super::forms::{self, Weight};

/// A `6 × 6` weight on `(E, Z₀H)`, rows indexing the first operand.
pub type FormWeight = Weight;
use super::power::CM_TO_M_OVER_Z0;
use super::*;
use crate::problem::material;
use lamina_core::ModalDerivativeBackend;
use std::sync::Arc;

/// ε₀ in F/m.
const EPSILON_0: f64 = 8.854_187_818_8e-12;
const M_PER_CM: f64 = 0.01;

/// A quadratic form of two modes `a` (first) and `b` (second).
#[derive(Clone, Debug, PartialEq)]
pub enum FieldForm {
    /// `½ ∫ (E_b × H_a*) · x̂ dz` in W/m: the complex power flux; its real
    /// part is the time-averaged longitudinal power when `a = b`.
    PowerFlux,
    /// `½ ∫ (E_a × H_b) · x̂ dz` in W/m, unconjugated: the bilinear
    /// (reciprocity) product used for pole-residue normalisation.
    Cross,
    /// `¼ ε₀ ∫ E_a† ε E_b dz` in J/m², with ε the relative permittivity
    /// tensor of each region at the modes' frequency (no dispersive
    /// correction).
    ElectricEnergy,
    /// `¼ μ₀ ∫ H_a† μ H_b dz` in J/m², with μ the relative permeability
    /// tensor of each region at the modes' frequency.
    MagneticEnergy,
    /// `∫ f_a^{†,ᵀ} W f_b dz` in V²/m, with `f` as in the module docs,
    /// conjugating `f_a` when `conjugate` is true.
    Custom {
        weight: Box<FormWeight>,
        conjugate: bool,
    },
}

/// Each form's integral over each region, with the region boundaries.
#[derive(Clone, Debug)]
pub struct FieldIntegrals {
    pub forms: Vec<FieldForm>,
    /// `values[form][region]`, regions ordered left exterior, layers left to
    /// right, right exterior.
    pub values: Vec<Vec<Complex>>,
    /// Interface positions in metres, the first interface at z = 0:
    /// `boundaries_m[i]` is the left edge of layer `i`, and the last entry
    /// is the right edge of the last layer.
    pub boundaries_m: Vec<f64>,
}

#[derive(Debug, thiserror::Error)]
pub enum FieldIntegralError {
    #[error("form {index} has a non-finite weight entry")]
    InvalidWeight { index: usize },
    #[error("a mode has no accepted branch evidence")]
    Ineligible,
    #[error("the two modes are not on the same stack at the same frequency")]
    Incompatible,
    #[error("the fields of a mode do not decay into the open {side:?} exterior")]
    GrowingExterior { side: lamina_core::StackSide },
    #[error("the basis mode is ill-conditioned and has no normalised fields")]
    IllConditioned,
    #[error("constitutive tensors unavailable in region {region:?}")]
    Material { region: lamina_core::StackRegion },
    #[error(transparent)]
    Pml(#[from] PmlIntegral),
    #[error("closed-form integration failed")]
    Integrals(#[source] Arc<dyn std::error::Error + Send + Sync>),
}

impl ModePoint {
    /// Region-resolved closed-form integrals of `forms` of this mode (`a`,
    /// amplitude `amplitudes[0]`) and `other` (`b`, amplitude
    /// `amplitudes[1]`), relative to the field-recovery seed. Both modes must
    /// be on the same stack at the same frequency. A side closed by a PML is
    /// refused.
    pub fn field_integrals_with<B: ModalDerivativeBackend>(
        &self,
        other: &ModePoint,
        backend: &B,
        amplitudes: [Complex; 2],
        forms: &[FieldForm],
    ) -> Result<FieldIntegrals, FieldIntegralError> {
        use FieldIntegralError::*;
        for (index, form) in forms.iter().enumerate() {
            if let FieldForm::Custom { weight, .. } = form
                && !weight
                    .iter()
                    .flatten()
                    .all(|z| z.re.is_finite() && z.im.is_finite())
            {
                return Err(InvalidWeight { index });
            }
        }
        let [sa, sb] = [self, other].map(|p| p.signature().map_err(|_| Ineligible));
        let (sa, sb) = (sa?, sb?);
        let provenance = self.provenance();
        let stack = provenance.stack();
        let other_provenance = other.provenance();
        let other_stack = other_provenance.stack();
        let thickness = |s: &ModeStack| -> Vec<f64> {
            s.iter().map(|l| l.thickness().as_centimetres()).collect()
        };
        let close = |x: Complex, y: Complex| (x - y).norm() <= 1e-12 * x.norm().max(y.norm());
        if !close(sa.k0, sb.k0) || thickness(stack) != thickness(other_stack) {
            return Err(Incompatible);
        }
        let walls = crate::problem::walls(stack).map_err(|side| PmlIntegral { side })?;
        // Exterior integrals exist only for fields decaying away from the
        // stack on its open sides (not for leaky modes).
        for (index, side) in [lamina_core::StackSide::Left, lamina_core::StackSide::Right]
            .into_iter()
            .enumerate()
        {
            if walls[index].is_some() {
                continue;
            }
            for s in [sa, sb] {
                let scalar = s.exteriors()[index].into_iter();
                let pair = s.pairs[index].into_iter().flatten();
                let decaying = |kappa: Complex| kappa.im > 1e-9 * s.k0.norm();
                if !scalar.chain(pair).all(decaying) {
                    return Err(GrowingExterior { side });
                }
            }
        }

        let regions: Vec<_> = material::regions(stack).collect();
        let at = Complex::new(sa.k0.re, sa.k0.im);
        let energy = |index: usize| -> Result<Vec<Weight>, FieldIntegralError> {
            regions
                .iter()
                .map(|&(region, m)| {
                    let [values, _] =
                        material::full_tensors(region, m, at).map_err(|_| Material { region })?;
                    let zero = [[Complex::ZERO; 3]; 3];
                    Ok(match index {
                        0 => forms::blocks(&[values[0], zero]),
                        _ => forms::blocks(&[zero, values[1]]),
                    })
                })
                .collect()
        };
        let electric = energy(0)?;
        let magnetic = energy(1)?;
        let (flux, cross) = ([forms::flux()], [forms::cross()]);
        let customs: Vec<[Weight; 1]> = forms
            .iter()
            .filter_map(|f| match f {
                FieldForm::Custom { weight, .. } => Some([**weight]),
                _ => None,
            })
            .collect();
        let mut next_custom = customs.iter();
        let specs: Vec<(bool, &[Weight])> = forms
            .iter()
            .map(|f| match f {
                FieldForm::PowerFlux => (true, &flux[..]),
                FieldForm::Cross => (false, &cross[..]),
                FieldForm::ElectricEnergy => (true, &electric[..]),
                FieldForm::MagneticEnergy => (true, &magnetic[..]),
                FieldForm::Custom { conjugate, .. } => (
                    *conjugate,
                    &next_custom.next().expect("one per custom form")[..],
                ),
            })
            .collect();
        let raw = forms::still_forms(backend, [self, other], amplitudes, &specs)
            .map_err(|_| Ineligible)?
            .map_err(Integrals)?;
        let values = forms
            .iter()
            .zip(raw)
            .map(|(form, regions)| {
                let factor = match form {
                    FieldForm::PowerFlux | FieldForm::Cross => 0.5 * CM_TO_M_OVER_Z0,
                    // ¼ ε₀ ∫ E†εE, and ¼ μ₀ ∫ H†μH = ¼ ε₀ ∫ η†μη with η = Z₀H.
                    FieldForm::ElectricEnergy | FieldForm::MagneticEnergy => {
                        0.25 * EPSILON_0 * M_PER_CM
                    }
                    FieldForm::Custom { .. } => M_PER_CM,
                };
                regions.into_iter().map(|v| v * factor).collect()
            })
            .collect();
        let boundaries_m = std::iter::once(0.)
            .chain(thickness(stack).into_iter().scan(0., |z, d| {
                *z += d * M_PER_CM;
                Some(*z)
            }))
            .collect();
        Ok(FieldIntegrals {
            forms: forms.to_vec(),
            values,
            boundaries_m,
        })
    }
}

impl FieldForm {
    /// Whether the first operand is conjugated.
    fn hermitian(&self) -> bool {
        match self {
            Self::PowerFlux | Self::ElectricEnergy | Self::MagneticEnergy => true,
            Self::Cross => false,
            Self::Custom { conjugate, .. } => *conjugate,
        }
    }
}

impl BasisMode {
    /// Region-resolved closed-form integrals of `forms` of this normalised
    /// basis mode (`a`) and `other` (`b`), at the basis's own normalisation:
    /// unit unconjugated self-pairing, so [`FieldForm::Cross`] is 1 W/m on
    /// the diagonal and vanishes between distinct modes. A mode replaced by
    /// its near-degenerate group's Löwdin combination is integrated as that
    /// combination. Leaky modes (growing exteriors) and PML sides are
    /// refused.
    pub fn field_integrals_with<B: ModalDerivativeBackend>(
        &self,
        other: &BasisMode,
        backend: &B,
        forms: &[FieldForm],
    ) -> Result<FieldIntegrals, FieldIntegralError> {
        let (ta, tb) = (self.terms(), other.terms());
        if ta.is_empty() || tb.is_empty() {
            return Err(FieldIntegralError::IllConditioned);
        }
        let mut total: Option<FieldIntegrals> = None;
        for (pa, ca) in ta {
            for (pb, cb) in tb {
                let part = pa.field_integrals_with(pb, backend, [Complex::ONE; 2], forms)?;
                match &mut total {
                    None => {
                        let mut first = part;
                        for (form, regions) in forms.iter().zip(&mut first.values) {
                            let w = if form.hermitian() {
                                ca.conj() * cb
                            } else {
                                ca * cb
                            };
                            regions.iter_mut().for_each(|v| *v *= w);
                        }
                        total = Some(first);
                    }
                    Some(sum) => {
                        for ((form, acc), add) in
                            forms.iter().zip(&mut sum.values).zip(&part.values)
                        {
                            let w = if form.hermitian() {
                                ca.conj() * cb
                            } else {
                                ca * cb
                            };
                            acc.iter_mut().zip(add).for_each(|(a, v)| *a += w * v);
                        }
                    }
                }
            }
        }
        Ok(total.expect("non-empty terms"))
    }
}
