//! N5: continuation of a basis mode with its radius from the certified ladder.
use lamina_mode::prelude::*;
use lamina_mode::{
    BranchFailure, BranchSettings, LocalAnalyticityAssumption, ModeFamily, continue_guided_mode,
};
use std::f64::consts::TAU;

fn slab() -> lamina_mode::ModeStack {
    Stack::from_analytical_materials(Constant::dielectric(2.25), Constant::dielectric(2.25))
        .analytical_layer(Constant::dielectric(4.0), Length::centimetres(1.2))
        .finalise()
        .into()
}

fn basis(wavelength_cm: f64, family: ModeFamily) -> GuidedBasis {
    enumerate_guided_modes(
        slab(),
        GuidedWindow::new(Length::centimetres(wavelength_cm), family),
    )
    .unwrap()
}

fn settings(radius: f64) -> BranchSettings {
    BranchSettings {
        local_assumption:
            LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness,
        domain_assumption: AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
        radius,
        minimum_step: 1e-7,
        retries: 40,
        refinement: Default::default(),
        slope: Default::default(),
    }
}

/// Every mode of a multimode slab, continued from λ = 1 to 0.9 cm with a
/// caller radius far wider than the ladder spacing, ends on the same-order
/// mode of a fresh enumeration; the radius used comes from the ladder.
#[test]
// Both bases are indexed by the same order on purpose.
#[allow(clippy::needless_range_loop)]
fn every_mode_follows_its_branch_with_the_ladder_radius() {
    for family in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        let start = basis(1.0, family.into());
        assert!(start.is_complete() && start.modes.len() >= 3);
        let end_wavelength = 0.9;
        let fresh = basis(end_wavelength, family.into());
        let targets: Vec<f64> = (1..=10).map(|i| TAU / (1.0 - 0.01 * i as f64)).collect();
        for index in 0..start.modes.len() {
            let trace =
                continue_guided_mode(&start, index, Scatter2::new(), &targets, settings(10.0))
                    .unwrap();
            assert!(
                trace.stop.is_none(),
                "{family:?} mode {index}: {:?}",
                trace.stop
            );
            let end = trace.points.last().unwrap().physical_coordinate();
            let expected = fresh.modes[index].physical_coordinate();
            assert!(
                (end - expected).norm() < 1e-9 * expected.norm(),
                "{family:?} mode {index}: continued to {end}, fresh {expected}"
            );
            assert!(trace.radii.iter().all(|&r| r < 10.0));
        }
    }
}

#[test]
fn an_incomplete_basis_is_refused() {
    let mut window = GuidedWindow::new(Length::centimetres(1.0), Polarisation::TransverseElectric);
    window.max_subdivisions = 0;
    let partial = enumerate_guided_modes(slab(), window).unwrap();
    assert!(!partial.is_complete());
    let result = continue_guided_mode(&partial, 0, Scatter2::new(), &[TAU * 1.01], settings(10.0));
    assert!(matches!(result, Err(BranchFailure::InvalidRequest)));
}
