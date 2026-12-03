//! Follow the first hBN type-I branch through a real zero-group-velocity fold.
#[path = "support/hbn.rs"]
mod hbn;
use hbn::*;
use lamina_core::{FieldSampling, LayerSampling, Scatter2};
use lamina_mode::*;
use std::{fs, io::Write, path::Path};
const LOCAL: LocalAnalyticityAssumption =
    LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness;
fn settings() -> ArclengthSettings {
    ArclengthSettings {
        branch: BranchSettings {
            local_assumption: LOCAL,
            domain_assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
            radius: 0.01,
            minimum_step: 1e-3,
            retries: 20,
            refinement: Default::default(),
            slope: Default::default(),
        },
        step: 20.,
        frequency_radius: 0.05,
        frequency: FrequencyStation {
            continuation: Default::default(),
            exterior_assumption: ExteriorAnalyticAssumption::CallerAssumedHolomorphicNonzero,
            exclusions: vec![],
        },
        k0_bounds: [k0_of(829.), f64::MAX],
        beta_bounds: [0., f64::MAX],
        max_points: 2000,
        fold_tolerance: 1e-12,
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).ok_or("supply output directory")?;
    let out = Path::new(&name);
    fs::create_dir_all(out)?;
    let stack = hbn_film(hbn(0., 0.), 100.);
    let k0 = k0_of(829.);
    let seed = root(&stack, 829., 1.1934 * k0, 0.05);
    let targets: Vec<_> = (1..=40)
        .map(|i| k0_of(829. + (829.176764 - 829.) * i as f64 / 40.))
        .collect();
    let plain = seed.continue_with(Scatter2::new(), &targets, settings().branch)?;
    assert!(plain.stop.is_some());
    let trace = seed.continue_through_folds_with(Scatter2::new(), 1., &settings())?;
    assert!(matches!(trace.end, ArclengthEnd::Bounds));
    assert_eq!(trace.folds.len(), 1);
    let fold = &trace.folds[0];
    let nu = fold.k0.re / k0_of(1.);
    assert!((nu - 829.076764).abs() < 2e-6);
    assert!(fold.side_slopes[0].re > 0. && fold.side_slopes[1].re < 0.);
    assert!(fold.slope.norm() < 1e-6);
    let mut f = fs::File::create(out.join("stopped-light.csv"))?;
    writeln!(f, "beta_per_um,wavenumber_per_cm,vg_over_c,control")?;
    for (i, p) in trace.points.iter().enumerate() {
        let sig = p.signature().map_err(Clone::clone)?;
        let slope = p
            .local_derivatives_with(
                Scatter2::new(),
                &[PhysicalParameter::K0, PhysicalParameter::Beta],
                LOCAL,
                Default::default(),
            )?
            .implicit_slope(ImplicitSlopeRequest::K0PerBeta, Default::default())?
            .value;
        writeln!(
            f,
            "{},{},{},{:?}",
            sig.k_parallel.re / 1e4,
            sig.k0.re / k0_of(1.),
            slope.re,
            if i == 0 {
                None
            } else {
                Some(trace.controls[i - 1])
            }
        )?;
    }
    // Accepted points on both sides also have certified, opposite energy transport.
    let mut pows = vec![];
    for p in &fold.sides {
        let profile = p.guided_power_profile_with(
            Scatter2::new(),
            &FieldSampling::new().layer(0, LayerSampling::uniform(5)),
            Default::default(),
        )?;
        let ProfileNormalization::GuidedPower(power) = profile.normalization else {
            panic!()
        };
        pows.push(power.signed_power_w_per_m);
    }
    assert_eq!(pows[0].signum(), 1.);
    assert_eq!(pows[1].signum(), -1.);
    let plain_nu = plain
        .points
        .last()
        .unwrap()
        .signature()
        .map_err(Clone::clone)?
        .k0
        .re
        / k0_of(1.);
    assert!(plain_nu < nu);
    fs::write(
        out.join("stopped-light.json"),
        format!(
            "{{\"fold_wavenumber_per_cm\":{nu},\"reference_per_cm\":829.076764,\"fold_beta_per_um\":{},\"fold_vg_over_c\":{},\"side_vg_over_c\":[{},{}],\"signed_side_power_w_per_m\":[{},{}],\"plain_reached_wavenumber_per_cm\":{},\"plain_stopped\":true,\"accepted_points\":{},\"retries\":{},\"frequency_controls\":{}}}\n",
            fold.beta.re / 1e4,
            fold.slope.re,
            fold.side_slopes[0].re,
            fold.side_slopes[1].re,
            pows[0],
            pows[1],
            plain_nu,
            trace.points.len(),
            trace.retries.len(),
            trace
                .controls
                .iter()
                .filter(|x| matches!(x, Control::Beta))
                .count()
        ),
    )?;
    let mut energy = fs::File::create(out.join("hyperbolic-energy-flow.csv"))?;
    writeln!(
        energy,
        "wavenumber_per_cm,n_eff,group_index,energy_group_index,signed_power_w_per_m"
    )?;
    for (nu, n) in [(801., 40.973), (1501., 31.373)] {
        let point = root(&stack, nu, n * k0_of(nu), 0.01);
        let g = point.guided_group_index_with(&Scatter2::new(), Default::default(), 1e-8)?;
        let p = point.guided_power_profile_with(
            Scatter2::new(),
            &FieldSampling::new().layer(0, LayerSampling::uniform(5)),
            Default::default(),
        )?;
        let ProfileNormalization::GuidedPower(power) = p.normalization else {
            panic!()
        };
        assert_eq!(g.value.signum(), power.signed_power_w_per_m.signum());
        assert_eq!(g.value.signum(), if nu < 1000. { -1. } else { 1. });
        writeln!(
            energy,
            "{nu},{},{},{},{}",
            point.physical_coordinate().re / k0_of(nu),
            g.value,
            g.energy_estimate,
            power.signed_power_w_per_m
        )?;
    }
    println!(
        "hBN fold at {nu} cm^-1, ordinary continuation stops at {plain_nu}; {} fold-aware stations",
        trace.points.len()
    );
    Ok(())
}
