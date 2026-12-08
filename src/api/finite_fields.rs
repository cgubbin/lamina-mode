//! Conditioned finite-distance scalar fields using the existing core evaluator.
//! Reflection supplies the opposite outgoing ray; no second Maxwell kernel.
use super::*;
use crate::problem::material;
use lamina_core::{
    ConstitutiveClass, ElectromagneticFields, ExteriorSampling, FieldPosition, FieldSampling,
    LayerSampling, ModalFieldBackend, ResolvedLayerPosition, Stack, UnscaledFieldResult,
    VectorField,
};
use lamina_units::Length;
use ndarray::Array1;

type Sample = [Complex; 6];
fn norm(q: &[Complex]) -> f64 {
    q.iter().fold(0.0_f64, |n, z| n.hypot(z.norm()))
}
fn tangent(q: &Sample) -> [Complex; 4] {
    [q[0], q[1], q[3], q[4]]
}
fn mirror_sample(q: Sample) -> Sample {
    [q[0], q[1], -q[2], -q[3], -q[4], q[5]]
}
fn mirror_sampling(
    stack: &ModeStack,
    sampling: &FieldSampling<f64>,
) -> Result<FieldSampling<f64>, FieldRecoveryError> {
    let resolved = sampling
        .resolve(stack)
        .map_err(|_| FieldRecoveryError::FiniteDistanceUnsupported)?;
    let mut s = FieldSampling::new();
    for p in resolved.positions() {
        s = match *p {
            FieldPosition::LeftExterior { distance } => {
                s.right_exterior(ExteriorSampling::point(distance))
            }
            FieldPosition::RightExterior { distance } => {
                s.left_exterior(ExteriorSampling::point(distance))
            }
            FieldPosition::Layer { index, position } => {
                let i = index.get();
                let d = stack.layers_left_to_right()[i].thickness().as_centimetres();
                let x = match position {
                    ResolvedLayerPosition::FromLeft(x) => x.as_centimetres(),
                    ResolvedLayerPosition::FromRight(x) => d - x.as_centimetres(),
                    ResolvedLayerPosition::Fraction(f) => d * f,
                };
                s.layer(
                    stack.len() - 1 - i,
                    LayerSampling::point(Length::centimetres(d - x)),
                )
            }
        };
    }
    Ok(s)
}

pub(super) fn recover<B: ModalFieldBackend<Region>>(
    point: &ModePoint,
    backend: &B,
    sampling: &FieldSampling<f64>,
    settings: FieldRecoverySettings,
    original: UnscaledFieldResult,
) -> Result<ModeFields, FieldRecoveryError> {
    let unsupported = || FieldRecoveryError::FiniteDistanceUnsupported;
    let signature = point
        .signature()
        .map_err(|e| FieldRecoveryError::Branch(e.clone()))?;
    let provenance = point.provenance();
    let stack = provenance.stack();
    let polarisation = provenance.polarisation().ok_or_else(unsupported)?;
    if !stack.is_open() || stack.len() < 2 || signature.k0.im != 0. || signature.k0.re <= 0. {
        return Err(unsupported());
    }
    let mut indices = Vec::new();
    for (region, m) in material::regions(stack) {
        if m.class() != ConstitutiveClass::Isotropic {
            return Err(unsupported());
        }
        let t = material::tensors(region, m, signature.k0).map_err(|_| unsupported())?;
        let [eps, mu] = t.map(|t| t.entries()[0]);
        if [eps, mu]
            .iter()
            .any(|v| v.im != 0. || !v.re.is_finite() || v.re <= 0.)
        {
            return Err(unsupported());
        }
        indices.push(eps.re * mu.re);
    }
    // Local continuation from the real-beta radiation sector. Check the sheet
    // independently: a small interior matching residual cannot establish it.
    let roots = [signature.left, signature.right];
    for (n2, root) in [indices[0], *indices.last().ok_or_else(unsupported)?]
        .into_iter()
        .zip(roots)
    {
        let root = root.ok_or_else(unsupported)?;
        let k0 = signature.k0.re;
        let q = n2 * k0 * k0 - signature.k_parallel.re.powi(2);
        let scale = n2 * k0 * k0 + signature.k_parallel.re.powi(2);
        if q.abs() <= 1e-10 * scale || (q > 0. && root.re <= 0.) || (q < 0. && root.im <= 0.) {
            return Err(unsupported());
        }
    }
    let mut reflected = Stack::builder(
        stack.right_exterior().clone(),
        stack.left_exterior().clone(),
    );
    for layer in stack.iter().rev() {
        reflected = reflected.layer(layer.material().clone(), layer.thickness());
    }
    let reflected = reflected.finalise();
    let count = original.fields.sampling().len();
    let mut probes = sampling.clone();
    for cut in 1..stack.len() {
        probes = probes.layer(cut, LayerSampling::point(Length::zero()));
    }
    let reflected_probes = mirror_sampling(stack, &probes)?;
    let right = backend
        .unscaled_fields(
            stack,
            signature.k0,
            signature.k_parallel,
            roots,
            polarisation,
            &probes,
            Complex::ONE,
        )
        .map_err(FieldRecoveryError::Core)?;
    let left = backend
        .unscaled_fields(
            &reflected,
            signature.k0,
            signature.k_parallel,
            [roots[1], roots[0]],
            polarisation,
            &reflected_probes,
            Complex::ONE,
        )
        .map_err(FieldRecoveryError::Core)?;
    let r = super::integration::samples(&right.fields);
    let l: Vec<_> = super::integration::samples(&left.fields)
        .into_iter()
        .map(mirror_sample)
        .collect();
    let lm = l[count..]
        .iter()
        .map(|q| norm(&tangent(q)))
        .fold(0., f64::max);
    let rm = r[count..]
        .iter()
        .map(|q| norm(&tangent(q)))
        .fold(0., f64::max);
    if lm == 0. || rm == 0. || !lm.is_finite() || !rm.is_finite() {
        return Err(FieldRecoveryError::FiniteDistanceConditioning);
    }
    let best = (count..r.len())
        .max_by(|&a, &b| {
            let score = |i| (norm(&tangent(&l[i])) / lm) * (norm(&tangent(&r[i])) / rm);
            score(a).total_cmp(&score(b))
        })
        .ok_or_else(unsupported)?;
    let cut = best - count + 1;
    let lt = tangent(&l[best]);
    let rt = tangent(&r[best]);
    let ls = norm(&lt);
    let rs = norm(&rt);
    if ls == 0. || rs == 0. {
        return Err(FieldRecoveryError::FiniteDistanceConditioning);
    }
    let ln = lt.map(|v| v / ls);
    let rn = rt.map(|v| v / rs);
    let a = ln
        .iter()
        .zip(rn)
        .map(|(v, w)| v.conj() * w)
        .sum::<Complex>();
    let defect = norm(&std::array::from_fn::<_, 4, _>(|i| a * ln[i] - rn[i])) / (a.norm() + 1.);
    if !defect.is_finite() || defect > settings.relative_matching_limit {
        return Err(FieldRecoveryError::MatchingDefect {
            defect,
            limit: settings.relative_matching_limit,
        });
    }
    let alpha = a * (rs / ls);
    if alpha == Complex::ZERO || !alpha.re.is_finite() || !alpha.im.is_finite() {
        return Err(FieldRecoveryError::FiniteDistanceConditioning);
    }
    let mut rows = Vec::with_capacity(count);
    for (i, p) in original.fields.sampling().positions().iter().enumerate() {
        let left_half = match *p {
            FieldPosition::LeftExterior { .. } => true,
            FieldPosition::RightExterior { .. } => false,
            FieldPosition::Layer { index, .. } => index.get() < cut,
        };
        let q = if left_half {
            l[i].map(|v| alpha * v * settings.amplitude)
        } else {
            r[i].map(|v| v * settings.amplitude)
        };
        if q.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(FieldRecoveryError::FiniteDistanceConditioning);
        }
        rows.push(q);
    }
    let component = |j| Array1::from_iter(rows.iter().map(|q| q[j]));
    let fields = original.fields.map_quantity(|_| {
        ElectromagneticFields::from_parts(
            VectorField::new(component(0), component(1), component(2))
                .expect("same sample lengths"),
            VectorField::new(component(3), component(4), component(5))
                .expect("same sample lengths"),
        )
    });
    Ok(ModeFields {
        point: point.clone(),
        fields,
        source_backend: point.backend(),
        recovery_backend: std::any::type_name::<B>(),
        gauge: "two-sided outgoing rays, right core seed gauge",
        settings,
        source_evidence: point.evidence(),
        qualification: FieldQualification::FiniteDistance {
            matching_interface: cut,
            relative_matching_defect: defect,
            reflected_boundary_defect: left.relative_boundary_defect,
            reflected_characteristic: left.characteristic,
        },
        characteristic: original.characteristic,
        relative_boundary_defect: original.relative_boundary_defect,
        seed_residual: original.seed_residual,
        seed_scale: original.seed_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lamina_core::{Constant, Polarisation, Scatter2};
    fn point() -> ModePoint {
        let stack: ModeStack = Stack::from_analytical_materials(
            Constant::dielectric(3.476_f64.powi(2)),
            Constant::dielectric(1.444_f64.powi(2)),
        )
        .analytical_layer(
            Constant::dielectric(1.444_f64.powi(2)),
            Length::centimetres(0.000149),
        )
        .analytical_layer(
            Constant::dielectric(3.476_f64.powi(2)),
            Length::centimetres(0.000022),
        )
        .finalise()
        .into();
        let mut request = ModalBasisRequest::new(
            Length::micrometres(1.55),
            Polarisation::TransverseElectric.into(),
            ModalWindow::Chart {
                re: [0.4572604886933724, 0.4580500054603651],
                im: [-0.6903231932079773, -0.6736798026583563],
            },
        );
        request.recovery.policy = FieldRecoveryPolicy::FiniteDistance;
        modal_basis_in_window_with(&Scatter2::new(), stack, request)
            .unwrap()
            .modes
            .remove(0)
            .point
    }
    fn settings() -> FieldRecoverySettings {
        FieldRecoverySettings {
            policy: FieldRecoveryPolicy::FiniteDistance,
            ..Default::default()
        }
    }
    fn sampling() -> FieldSampling<f64> {
        FieldSampling::new().layer(1, LayerSampling::uniform(5))
    }
    #[test]
    fn incoming_sheet_is_rejected_even_when_the_interface_fit_is_tiny() {
        let mut p = point();
        let sig = p.signature.as_mut().unwrap();
        sig.left = sig.left.map(|v| -v);
        let e = p
            .recover_fields_with(Scatter2::new(), &sampling(), settings())
            .unwrap_err();
        assert!(matches!(
            e.cause,
            FieldRecoveryError::FiniteDistanceUnsupported
        ));
    }
    #[test]
    fn off_root_signature_fails_the_independent_matching_gate() {
        let mut p = point();
        let sig = p.signature.as_mut().unwrap();
        sig.k_parallel += sig.k0 * 1e-6;
        sig.left =
            Some((sig.k0 * sig.k0 * 3.476_f64.powi(2) - sig.k_parallel * sig.k_parallel).sqrt());
        let mut right =
            (sig.k0 * sig.k0 * 1.444_f64.powi(2) - sig.k_parallel * sig.k_parallel).sqrt();
        if right.im < 0. {
            right = -right;
        }
        sig.right = Some(right);
        let e = p
            .recover_fields_with(Scatter2::new(), &sampling(), settings())
            .unwrap_err();
        assert!(
            matches!(e.cause, FieldRecoveryError::MatchingDefect { .. }),
            "{e:?}"
        );
    }
    #[test]
    fn matching_limit_is_independent_and_invalid_settings_remain_errors() {
        let p = point();
        let bad = FieldRecoverySettings {
            relative_matching_limit: f64::NAN,
            ..settings()
        };
        assert!(matches!(
            p.recover_fields_with(Scatter2::new(), &sampling(), bad)
                .unwrap_err()
                .cause,
            FieldRecoveryError::InvalidSettings
        ));
        let zero = FieldRecoverySettings {
            relative_matching_limit: 0.,
            ..settings()
        };
        assert!(matches!(
            p.recover_fields_with(Scatter2::new(), &sampling(), zero)
                .unwrap_err()
                .cause,
            FieldRecoveryError::MatchingDefect { .. }
        ));
    }
    #[test]
    fn finite_distance_fields_do_not_qualify_pole_normalisation() {
        let p = point();
        let error = p
            .normalize_with(
                Scatter2::new(),
                PoleVariable::BetaAtFixedK0,
                AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
                PoleNormalizationSettings::default(),
                settings(),
            )
            .unwrap_err();
        assert!(matches!(
            error.cause,
            NormalizationError::FiniteDistanceUnsupported
        ));
    }
}
