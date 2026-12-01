//! `crate-surface`: the default guided window reproduces an explicit one.
use lamina_mode::prelude::*;
use lamina_mode::{ModeFamily, ModePoint};
use std::f64::consts::TAU;

const WAVELENGTH_CM: f64 = 1.0;
const EPS: [f64; 3] = [1.0, 4.0, 2.25]; // left, core, right

fn slab() -> lamina_mode::ModeStack {
    Stack::from_analytical_materials(Constant::vacuum(), Constant::dielectric(EPS[2]))
        .analytical_layer(Constant::dielectric(EPS[1]), Length::centimetres(1.2))
        .finalise()
        .into()
}

fn betas(modes: &[ModePoint]) -> Vec<f64> {
    modes.iter().map(|p| p.physical_coordinate().re).collect()
}

fn solve(window: GuidedWindow) -> Vec<f64> {
    let basis = enumerate_guided_modes(slab(), window).expect("enumeration");
    assert!(basis.is_complete(), "incomplete: {:?}", basis.unresolved);
    betas(&basis.modes)
}

fn same(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-12 * y.abs(), "{x} vs {y}");
    }
}

#[test]
fn default_window_matches_explicit_window() {
    let k0 = TAU / WAVELENGTH_CM;
    for pol in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        let default = GuidedWindow::new(Length::centimetres(WAVELENGTH_CM), pol);
        let explicit = GuidedWindow {
            abs_beta: [0., 1.01 * k0 * EPS[1].sqrt()],
            ..default
        };
        let (d, e) = (solve(default), solve(explicit));
        assert!(d.len() >= 2, "expected a multimode slab, got {d:?}");
        same(&d, &e);
    }
}

#[test]
fn every_mode_family_is_the_te_tm_union() {
    let w = |f: ModeFamily| GuidedWindow::new(Length::centimetres(WAVELENGTH_CM), f);
    let mut union = solve(w(Polarisation::TransverseElectric.into()));
    union.extend(solve(w(Polarisation::TransverseMagnetic.into())));
    union.sort_by(|a, b| b.total_cmp(a));
    let all = solve(w(ModeFamily::All));
    assert_eq!(all.len(), union.len(), "{all:?} vs {union:?}");
    for (x, y) in all.iter().zip(&union) {
        assert!((x - y).abs() <= 1e-8 * y, "{x} vs {y}");
    }
}
