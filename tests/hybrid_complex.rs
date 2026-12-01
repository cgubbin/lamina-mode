//! Leaky and quasi-normal searches of stacks with full-tensor layers and
//! isotropic exteriors, through the coupled channel.
use lamina_core::{
    AnalyticalMaterialHandle, AnalyticalTensorMaterialHandle, Channel, Constant, ConstitutiveError,
    Layer, Polarisation, Rotation, Scatter2, Stack, StackRegion, Transfer4,
};
use lamina_materials::PrincipalAxes;
use lamina_mode::*;
use lamina_units::Length;

const ASSUME: AnalyticAssumption = AnalyticAssumption::CallerAssumedHolomorphicPoleFree;
const TE: Polarisation = Polarisation::TransverseElectric;
const TM: Polarisation = Polarisation::TransverseMagnetic;

fn cm(x: f64) -> Length<f64> {
    Length::centimetres(x)
}

fn isotropic(epsilon: f64) -> Region {
    AnalyticalMaterialHandle::new(Constant::dielectric(epsilon)).into()
}

fn uniaxial(ordinary: f64, extraordinary: f64, theta: f64, phi: f64) -> Region {
    Region::oriented(
        AnalyticalTensorMaterialHandle::new(PrincipalAxes::uniaxial(
            Constant::dielectric(ordinary),
            Constant::dielectric(extraordinary),
        )),
        Rotation::from_optic_axis(theta, phi),
    )
}

/// A film over a substrate denser than its effective index: leaky modes.
fn leaky(film: Region) -> ModeStack {
    Stack::builder(isotropic(1.0), isotropic(2.25))
        .layer(film, cm(0.3))
        .finalise()
}

/// The accepted roots `(native, physical)` of a plan.
macro_rules! roots {
    ($plan:expr) => {{
        let report = $plan
            .solve(
                DiscoveryConfig::default(),
                RefinementConfig::default(),
                MatchConfig::default(),
            )
            .unwrap();
        let mut roots: Vec<(Complex, Complex)> = report
            .groups()
            .iter()
            .map(|g| {
                let m = &report.observations()[g.members()[0]];
                (m.native_coordinate(), m.physical_coordinate())
            })
            .collect();
        roots.sort_by(|a, b| a.1.re.total_cmp(&b.1.re).then(a.1.im.total_cmp(&b.1.im)));
        roots
    }};
}

/// The roots of a canonical in-plane plan.
macro_rules! propagation {
    ($problem:expr) => {
        roots!(
            $problem
                .canonical_plan(
                    InPlaneSearchExtent {
                        max_parallel_wavenumber: 24.0,
                        imaginary_margin: 0.05,
                    },
                    ReferenceSelection::Sheet(CoordinateSheet::Principal),
                    ConformalChartConfig::default(),
                    ASSUME,
                )
                .unwrap()
        )
    };
}

/// The roots of a canonical spectral plan.
macro_rules! spectral {
    ($problem:expr) => {
        roots!(
            $problem
                .canonical_plan(
                    WavenumberSearchExtent {
                        max_vacuum_wavenumber: 8.0,
                        imaginary_margin: 0.05,
                    },
                    [ReferenceSelection::Sheet(CoordinateSheet::Principal); 2],
                    ConformalChartConfig::default(),
                    ASSUME,
                )
                .unwrap()
        )
    };
}

/// The roots found by `$problem` on a small chart box about each of
/// `$roots`, on the sheet that root selects.
macro_rules! near {
    ($problem:expr, $roots:expr) => {{
        let problem = $problem;
        let mut found = vec![];
        for &(z, beta) in $roots {
            let r = 0.02;
            let domain = problem
                .domain(
                    ConformalRegion::new(z.re - r, z.re + r, z.im - r, z.im + r).unwrap(),
                    ReferenceSelection::Coordinate {
                        reference: z,
                        coordinate: beta,
                    },
                    ConformalChartConfig::default(),
                    ASSUME,
                )
                .unwrap();
            found.extend(roots!(problem.plan(vec![domain], vec![]).unwrap()));
        }
        found
    }};
}

fn same(a: &[Complex], b: &[Complex], tol: f64) -> f64 {
    assert_eq!(a.len(), b.len(), "{a:?} {b:?}");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm() / y.norm())
        .inspect(|d| assert!(*d < tol, "{a:?} {b:?}"))
        .fold(0.0, f64::max)
}

#[test]
fn leaky_modes_of_full_class_isotropic_films_are_the_te_and_tm_modes() {
    // On chart boxes about the scalar roots, clear of the exterior branch
    // points κ = 0, where the 4×4 exterior projector is not evaluated.
    let k0 = 6.0;
    let full = leaky(uniaxial(4.0, 4.0, 0.4, 0.3));
    let scalar = leaky(isotropic(4.0));
    let (mut worst, mut count, mut complex) = (0.0_f64, 0, 0);
    for pol in [TE, TM] {
        let reference = propagation!(
            PropagationProblem::with_backend(scalar.clone(), k0, pol, Scatter2::new()).unwrap()
        );
        let coupled = near!(
            PropagationProblem::with_backend(full.clone(), k0, Channel::Coupled, Transfer4)
                .unwrap(),
            &reference
        );
        let r: Vec<Complex> = reference.iter().map(|x| x.1).collect();
        let c: Vec<Complex> = coupled.iter().map(|x| x.1).collect();
        worst = worst.max(same(&c, &r, 1e-9));
        count += r.len();
        complex += r.iter().filter(|b| b.im.abs() > 1e-6).count();
    }
    assert!(complex >= 2);
    println!(
        "leaky: {count} TE and TM roots ({complex} complex) found by the coupled channel to {worst:e} relative"
    );
}

#[test]
fn quasi_normal_modes_of_full_class_isotropic_slabs_are_the_te_and_tm_modes() {
    let exterior = |v: f64| ConstantExterior::new(Complex::new(v, 0.0), Complex::ONE).unwrap();
    let layers = |layer: Region| [Layer::new(layer, cm(0.5))];
    let (mut worst, mut count) = (0.0_f64, 0);
    for pol in [TE, TM] {
        let reference = spectral!(
            ConformalSpectralProblem::with_backend(
                exterior(1.0),
                exterior(2.25),
                layers(isotropic(9.0)),
                3.0,
                pol,
                Scatter2::new(),
            )
            .unwrap()
        );
        let coupled = near!(
            ConformalSpectralProblem::with_backend(
                exterior(1.0),
                exterior(2.25),
                layers(uniaxial(9.0, 9.0, 0.4, 0.3)),
                3.0,
                Channel::Coupled,
                Transfer4,
            )
            .unwrap(),
            &reference
        );
        let r: Vec<Complex> = reference.iter().map(|x| x.1).collect();
        let c: Vec<Complex> = coupled.iter().map(|x| x.1).collect();
        assert!(r.iter().any(|k| k.im.abs() > 1e-6), "{r:?}");
        worst = worst.max(same(&c, &r, 1e-9));
        count += r.len();
    }
    println!(
        "quasi-normal: {count} TE and TM poles found by the coupled channel to {worst:e} relative"
    );
}

#[test]
fn real_hybrid_leaky_search_roots_are_the_guided_modes() {
    // A whole canonical window, its sides placed off the exterior branch
    // points: the real roots of the search are the guided count's modes.
    let stack = leaky(uniaxial(4.0, 6.25, 0.6, 0.7));
    let k0 = 6.0;
    let problem =
        PropagationProblem::with_backend(stack.clone(), k0, Channel::Coupled, Transfer4).unwrap();
    let report = problem
        .canonical_plan(
            InPlaneSearchExtent {
                max_parallel_wavenumber: 23.7,
                imaginary_margin: 0.0517,
            },
            ReferenceSelection::Sheet(CoordinateSheet::Principal),
            ConformalChartConfig::default(),
            ASSUME,
        )
        .unwrap()
        .solve(
            DiscoveryConfig::default(),
            RefinementConfig::default(),
            MatchConfig::default(),
        )
        .unwrap();
    // Every characteristic evaluation succeeded: what is left unresolved
    // are clusters of complex roots the general plan does not split.
    let clusters = report
        .unresolved()
        .iter()
        .filter(|u| {
            assert!(
                matches!(u.cause, UnresolvedCause::Candidate { .. }),
                "{u:?}"
            );
            true
        })
        .count();
    let mut roots: Vec<Complex> = report
        .groups()
        .iter()
        .map(|g| report.observations()[g.members()[0]].physical_coordinate())
        .collect();
    roots.sort_by(|a, b| a.re.total_cmp(&b.re));
    let guided = enumerate_guided_modes_with(
        Transfer4,
        stack,
        GuidedWindow {
            wavelength: cm(std::f64::consts::TAU / k0),
            family: ModeFamily::All,
            direction: GuidedDirection::Forward,
            abs_beta: [0.0, 24.0],
            cutoff_margin: 1e-3 * k0,
            phase_tolerance: 1e-11,
            max_subdivisions: 1000,
            refinement: Default::default(),
            assumption: ASSUME,
        },
    )
    .unwrap();
    assert!(guided.is_complete());
    let line = guided.light_line;
    let real: Vec<Complex> = roots
        .iter()
        .copied()
        .filter(|b| b.im.abs() <= 1e-9 * b.norm() && b.re > line)
        .collect();
    let mut expected: Vec<Complex> = guided
        .modes
        .iter()
        .map(|m| m.physical_coordinate())
        .collect();
    expected.sort_by(|a, b| a.re.total_cmp(&b.re));
    let worst = same(&real, &expected, 1e-9);
    let leaky = roots.iter().filter(|b| b.im.abs() > 1e-6).count();
    println!(
        "hybrid leaky search: {} guided roots agree with the guided count to {worst:e}; {leaky} complex roots and {clusters} unresolved clusters of them",
        real.len()
    );
}

#[test]
fn an_anisotropic_exterior_is_refused_off_the_guided_sheet() {
    let stack: ModeStack = Stack::builder(isotropic(1.0), uniaxial(2.25, 3.1, 0.6, 0.7))
        .layer(uniaxial(4.0, 6.25, 0.6, 0.7), cm(0.3))
        .finalise();
    let refused = |error: &Diagnostic| {
        matches!(
            error.find_source::<ConstructionError>(),
            Some(ConstructionError::Constitutive(
                ConstitutiveError::Unsupported {
                    region: StackRegion::RightExterior,
                    ..
                }
            ))
        )
    };
    let error = PropagationProblem::with_backend(stack.clone(), 2.0, Channel::Coupled, Transfer4)
        .unwrap_err();
    assert!(refused(&error), "{error:?}");
    let error = FrequencyProblem::with_backend(stack.clone(), 1.0, Channel::Coupled, Transfer4)
        .unwrap_err();
    assert!(refused(&error), "{error:?}");
    // The guided sheet refuses it too: its incoming waves can make the 4×4
    // reference basis lose rank above the light line.
    let w = GuidedWindow {
        wavelength: cm(1.0),
        family: ModeFamily::All,
        direction: GuidedDirection::Forward,
        abs_beta: [0.0, 20.0],
        cutoff_margin: 1e-2,
        phase_tolerance: 1e-11,
        max_subdivisions: 1000,
        refinement: Default::default(),
        assumption: ASSUME,
    };
    let error = enumerate_guided_modes(stack, w).unwrap_err();
    assert!(
        matches!(
            error,
            EnumerationError::Constitutive(ConstitutiveError::Unsupported {
                region: StackRegion::RightExterior,
                ..
            })
        ),
        "{error:?}"
    );
}

/// B1 (`anisotropic-open-exteriors` 1b.1): a coupled-channel *chart* point
/// carries its exterior pairs, so the hybrid profile, group index and β rate
/// work on it and equal those of the same mode from the guided count.
#[test]
fn coupled_chart_points_support_hybrid_fields_and_rates() {
    let stack = leaky(uniaxial(4.0, 6.25, 0.6, 0.7));
    let k0 = 6.0;
    let problem =
        PropagationProblem::with_backend(stack.clone(), k0, Channel::Coupled, Transfer4).unwrap();
    let report = problem
        .canonical_plan(
            InPlaneSearchExtent {
                max_parallel_wavenumber: 23.7,
                imaginary_margin: 0.0517,
            },
            ReferenceSelection::Sheet(CoordinateSheet::Principal),
            ConformalChartConfig::default(),
            ASSUME,
        )
        .unwrap()
        .solve(
            DiscoveryConfig::default(),
            RefinementConfig::default(),
            MatchConfig::default(),
        )
        .unwrap();
    let guided = enumerate_guided_modes_with(
        Transfer4,
        stack.clone(),
        GuidedWindow {
            wavelength: cm(std::f64::consts::TAU / k0),
            family: ModeFamily::All,
            direction: GuidedDirection::Forward,
            abs_beta: [0.0, 24.0],
            cutoff_margin: 1e-3 * k0,
            phase_tolerance: 1e-11,
            max_subdivisions: 1000,
            refinement: Default::default(),
            assumption: ASSUME,
        },
    )
    .unwrap();
    assert!(guided.is_complete());
    let sampling = lamina_core::FieldSampling::new().layer_centres();
    let direction = HybridPerturbation::wavenumber(&stack, k0).unwrap();
    let mut checked = 0;
    for group in report.groups() {
        let chart = &report.observations()[group.members()[0]];
        let beta = chart.physical_coordinate();
        if beta.im.abs() > 1e-9 * beta.norm() || beta.re <= guided.light_line {
            continue;
        }
        let enumerated = guided
            .modes
            .iter()
            .find(|m| (m.physical_coordinate() - beta).norm() < 1e-9 * beta.norm())
            .expect("every real chart root is a counted mode");
        let profile = |p: &ModePoint| p.hybrid_power_profile_with(&Transfer4, &sampling).unwrap();
        let (a, b) = (profile(chart), profile(enumerated));
        assert!(
            (a.seed_power_w_per_m - b.seed_power_w_per_m).abs() < 1e-8 * b.seed_power_w_per_m.abs()
        );
        assert!((a.bilinear_norm_w_per_m - b.bilinear_norm_w_per_m).norm() < 1e-8);
        let rate = |p: &ModePoint| {
            p.hybrid_beta_rate_with(&Transfer4, &direction)
                .unwrap()
                .beta_rate
        };
        let (ra, rb) = (rate(chart), rate(enumerated));
        assert!((ra - rb).norm() < 1e-8 * rb.norm(), "{ra} vs {rb}");
        let group_index = |p: &ModePoint| p.hybrid_group_index_with(&Transfer4).unwrap().value;
        assert!((group_index(chart) - group_index(enumerated)).abs() < 1e-8);
        checked += 1;
    }
    assert!(checked >= 2, "{checked}");
}

fn branch_settings() -> BranchSettings {
    BranchSettings {
        local_assumption:
            LocalAnalyticityAssumption::CallerAssumedHolomorphicInK0AndBetaAndRegularInThickness,
        domain_assumption: ASSUME,
        radius: 1.0,
        minimum_step: 1e-7,
        retries: 60,
        refinement: Default::default(),
        slope: Default::default(),
    }
}

fn counted(stack: &ModeStack, k0: f64, family: ModeFamily) -> GuidedBasis {
    let basis = enumerate_guided_modes(
        stack.clone(),
        GuidedWindow::new(cm(std::f64::consts::TAU / k0), family),
    )
    .unwrap();
    assert!(basis.is_complete());
    basis
}

/// B2 (`coupled-channel-workflows` M2): every hybrid mode of a tilted
/// uniaxial film continued in k0 on the coupled channel lands, at every
/// requested k0, on a mode of an independent enumeration there.
#[test]
fn hybrid_branches_continue_in_k0_onto_counted_modes() {
    let stack = leaky(uniaxial(4.0, 6.25, 0.6, 0.7));
    let start = counted(&stack, 6.0, ModeFamily::All);
    assert!(start.modes.len() >= 2);
    let targets: Vec<f64> = (1..=6).map(|i| 6.0 + 0.05 * i as f64).collect();
    let fresh: Vec<GuidedBasis> = targets
        .iter()
        .map(|&k| counted(&stack, k, ModeFamily::All))
        .collect();
    for index in 0..start.modes.len() {
        // Each point continues with the backend it was solved with: the count
        // falls back to Transfer4 where Scatter4 refuses.
        let trace = match start.modes[index].backend() {
            name if name.ends_with("Scatter4") => continue_guided_mode(
                &start,
                index,
                lamina_core::Scatter4::new(),
                &targets,
                branch_settings(),
            ),
            _ => continue_guided_mode(&start, index, Transfer4, &targets, branch_settings()),
        }
        .unwrap();
        assert!(trace.stop.is_none(), "mode {index}: {:?}", trace.stop);
        for (k, basis) in fresh.iter().enumerate() {
            let at = trace
                .destinations
                .iter()
                .rposition(|&d| d == targets[k])
                .unwrap();
            let beta = trace.points[at + 1].physical_coordinate();
            let nearest = basis
                .modes
                .iter()
                .map(|m| (m.physical_coordinate() - beta).norm() / beta.norm())
                .fold(f64::INFINITY, f64::min);
            assert!(
                nearest < 1e-9,
                "mode {index} at k0 {}: {nearest:e}",
                targets[k]
            );
        }
    }
}

/// B2: an isotropic film's TE mode continued on the coupled channel follows
/// the same branch as on the TE channel.
#[test]
fn te_trace_on_the_coupled_channel_equals_the_te_channel() {
    let stack = leaky(isotropic(4.0));
    let targets: Vec<f64> = (1..=5).map(|i| 6.0 + 0.04 * i as f64).collect();
    let te = counted(&stack, 6.0, TE.into());
    let all = counted(&stack, 6.0, ModeFamily::All);
    let beta = te.modes[0].physical_coordinate();
    let index = all
        .modes
        .iter()
        .position(|m| (m.physical_coordinate() - beta).norm() < 1e-9 * beta.norm())
        .unwrap();
    let scalar =
        continue_guided_mode(&te, 0, Scatter2::new(), &targets, branch_settings()).unwrap();
    let coupled = continue_guided_mode(
        &all,
        index,
        lamina_core::Scatter4::new(),
        &targets,
        branch_settings(),
    )
    .unwrap();
    assert!(
        scalar.stop.is_none() && coupled.stop.is_none(),
        "{:?} {:?}",
        scalar.stop,
        coupled.stop
    );
    let (a, b) = (
        scalar.points.last().unwrap().physical_coordinate(),
        coupled.points.last().unwrap().physical_coordinate(),
    );
    assert!((a - b).norm() < 1e-9 * a.norm(), "{a} vs {b}");
}
