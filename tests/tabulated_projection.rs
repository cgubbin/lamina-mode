//! `guided-projection`: projection of tabulated fields under a declared
//! reconstruction, against known superpositions and the callable path.
use lamina_mode::core::{ExteriorSampling, LayerSampling, Wall, WallKind};
use lamina_mode::prelude::*;
use lamina_mode::units::LengthUnit;
use lamina_mode::{
    FieldRecoverySettings, GuidedProjectionInput, ModalBasisRequest, ModalWindow, ModeFamily,
    ProjectionSide, Reconstruction, TabulatedField, TabulatedProjectionError,
    basis_projection_tabulated, modal_basis_in_window_with, project_guided_field,
    project_guided_tabulated,
};
use std::f64::consts::TAU;

type Sample = [Complex; 6];
const WAVELENGTH_CM: f64 = 1.0;
const EPS: [f64; 4] = [1.0, 4.0, 3.0, 2.1];
const THICKNESS_CM: [f64; 2] = [0.5, 0.3];
const EDGES: [f64; 3] = [0.0, 0.5, 0.8];

fn basis(pol: Polarisation) -> GuidedBasis {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::dielectric(EPS[3]))
        .analytical_layer(
            Constant::dielectric(EPS[1]),
            Length::centimetres(THICKNESS_CM[0]),
        )
        .analytical_layer(
            Constant::dielectric(EPS[2]),
            Length::centimetres(THICKNESS_CM[1]),
        )
        .finalise();
    let b = enumerate_guided_modes(
        stack,
        GuidedWindow::new(Length::centimetres(WAVELENGTH_CM), pol),
    )
    .unwrap();
    assert!(b.is_complete() && b.modes.len() >= 2);
    b
}

fn coefficients(n: usize) -> Vec<Complex> {
    (0..n)
        .map(|m| Complex::new(0.7 - 0.4 * m as f64, 0.2 * m as f64 - 0.1))
        .collect()
}

/// Exterior reach: 14 decay lengths of the slowest-decaying mode.
fn reach(b: &GuidedBasis) -> [f64; 2] {
    let k0 = TAU / WAVELENGTH_CM;
    let beta = b.modes.last().unwrap().physical_coordinate().re;
    [EPS[0], EPS[3]].map(|e| 14. / (beta * beta - e * k0 * k0).sqrt())
}

/// The superposition F = Σ a_m f_m (unit-power fields) at positions inside
/// region `region` (0 left exterior, 1.. layers, last right exterior), as
/// local offsets in cm from that region's inner edge.
fn superposition(b: &GuidedBasis, region: usize, offsets: &[f64]) -> Vec<Sample> {
    let unit = LengthUnit::Centimetre;
    let sampling = match region {
        0 => FieldSampling::new()
            .left_exterior(ExteriorSampling::distances_in(offsets.to_vec(), unit)),
        3 => FieldSampling::new()
            .right_exterior(ExteriorSampling::distances_in(offsets.to_vec(), unit)),
        layer => {
            FieldSampling::new().layer(layer - 1, LayerSampling::offsets_in(offsets.to_vec(), unit))
        }
    };
    let a = coefficients(b.modes.len());
    let mut out = vec![[Complex::ZERO; 6]; offsets.len()];
    for (m, mode) in b.modes.iter().enumerate() {
        let p = mode
            .guided_power_profile_with(Scatter2::new(), &sampling, FieldRecoverySettings::default())
            .unwrap();
        let q = p.fields.quantity();
        let (e, h) = (q.electric(), q.magnetic());
        for (i, s) in out.iter_mut().enumerate() {
            let f = [e.x()[i], e.y()[i], e.z()[i], h.x()[i], h.y()[i], h.z()[i]];
            for c in 0..6 {
                s[c] += a[m] * f[c];
            }
        }
    }
    out
}

/// Region spans in the frame (cm): left exterior, layers, right exterior.
fn spans(b: &GuidedBasis) -> [[f64; 2]; 4] {
    let r = reach(b);
    [
        [-r[0], 0.],
        [0., EDGES[1]],
        [EDGES[1], EDGES[2]],
        [EDGES[2], EDGES[2] + r[1]],
    ]
}

/// Point data: `n` intervals per region, end points duplicated at interfaces.
fn point_data(b: &GuidedBasis, n: usize) -> (Vec<f64>, Vec<Sample>) {
    let (mut z, mut v) = (vec![], vec![]);
    for (region, [a, c]) in spans(b).into_iter().enumerate() {
        // Local offsets from the region's inner edge, formed directly so the
        // last one is exactly the layer thickness.
        let local: Vec<f64> = (0..=n)
            .map(|i| {
                // Layer widths from their thicknesses: 0.8 − 0.5 in the frame
                // is 0.30000000000000004, past the second layer's end.
                let width = match region {
                    1 | 2 => THICKNESS_CM[region - 1],
                    _ => c - a,
                };
                if region == 0 {
                    width * (n - i) as f64 / n as f64
                } else {
                    width * i as f64 / n as f64
                }
            })
            .collect();
        z.extend((0..=n).map(|i| a + (c - a) * i as f64 / n as f64));
        v.extend(superposition(b, region, &local));
    }
    (z, v)
}

/// Cell averages over `n` cells per region (8-point Gauss–Legendre per cell).
fn cell_data(b: &GuidedBasis, n: usize) -> (Vec<f64>, Vec<Sample>) {
    const X: [f64; 4] = [
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    const W: [f64; 4] = [
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_47,
        0.101_228_536_290_376_26,
    ];
    let (mut edges, mut v) = (vec![], vec![]);
    for (region, [a, c]) in spans(b).into_iter().enumerate() {
        let h = (c - a) / n as f64;
        let mut nodes = vec![];
        for i in 0..n {
            let mid = a + h * (i as f64 + 0.5);
            for x in X {
                for s in [-1., 1.] {
                    nodes.push(mid + s * x * 0.5 * h);
                }
            }
        }
        let local: Vec<f64> = nodes
            .iter()
            .map(|&x| if region == 0 { -x } else { x - a })
            .collect();
        let f = superposition(b, region, &local);
        for i in 0..n {
            let mut avg = [Complex::ZERO; 6];
            for (k, w) in W.iter().enumerate() {
                for s in 0..2 {
                    let f = f[i * 8 + 2 * k + s];
                    for c in 0..6 {
                        avg[c] += 0.5 * w * f[c];
                    }
                }
            }
            edges.push(a + h * i as f64);
            v.push(avg);
        }
    }
    edges.push(spans(b)[3][1]);
    (edges, v)
}

fn error(b: &GuidedBasis, r: Reconstruction<'_>) -> f64 {
    let p = project_guided_tabulated(
        b,
        0.,
        TabulatedField {
            wavelength_cm: WAVELENGTH_CM,
            reconstruction: r,
        },
        1e-10,
        FieldRecoverySettings::default(),
    )
    .unwrap();
    let a = coefficients(b.modes.len());
    let s = p.solution.expect("full rank");
    a.iter()
        .zip(s.coefficients.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max)
}

#[test]
fn coefficients_converge_at_each_rules_order() {
    for pol in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        let b = basis(pol);
        let levels = [64, 128, 256];
        let run = |rule: &dyn Fn(usize) -> f64| levels.map(rule);
        let linear = run(&|n| {
            let (z, v) = point_data(&b, n);
            error(
                &b,
                Reconstruction::Linear {
                    positions_cm: &z,
                    values: &v,
                },
            )
        });
        let quadratic = run(&|n| {
            let (z, v) = point_data(&b, n);
            error(
                &b,
                Reconstruction::Quadratic {
                    positions_cm: &z,
                    values: &v,
                },
            )
        });
        let cells = run(&|n| {
            let (e, v) = cell_data(&b, n);
            error(
                &b,
                Reconstruction::CellAverage {
                    edges_cm: &e,
                    values: &v,
                },
            )
        });
        let order = |e: [f64; 3]| (e[1] / e[2]).log2();
        eprintln!(
            "{pol:?}: linear {linear:?} (order {:.2}), quadratic {quadratic:?} (order {:.2}), \
             cells {cells:?} (order {:.2})",
            order(linear),
            order(quadratic),
            order(cells)
        );
        assert!(
            (order(linear) - 2.).abs() < 0.3,
            "linear order {}",
            order(linear)
        );
        assert!(
            (order(cells) - 2.).abs() < 0.3,
            "cell order {}",
            order(cells)
        );
        assert!(
            order(quadratic) > 2.7,
            "quadratic order {}",
            order(quadratic)
        );
        assert!(quadratic[2] < 1e-6, "quadratic finest {:.1e}", quadratic[2]);
    }
}

/// The same quadratic reconstruction as a callable through the adaptive
/// path: both integrate the identical F, so they differ only by mode-side
/// integration error.
#[test]
fn tabulated_and_callable_paths_agree_on_the_same_reconstruction() {
    for pol in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ] {
        let b = basis(pol);
        let (z, v) = point_data(&b, 32);
        let tabulated = project_guided_tabulated(
            &b,
            0.,
            TabulatedField {
                wavelength_cm: WAVELENGTH_CM,
                reconstruction: Reconstruction::Quadratic {
                    positions_cm: &z,
                    values: &v,
                },
            },
            1e-10,
            FieldRecoverySettings::default(),
        )
        .unwrap();
        // Triples (start index) of the quadratic reconstruction.
        let triples: Vec<usize> = (0..4)
            .flat_map(|r| (0..32).step_by(2).map(move |i| r * 33 + i))
            .collect();
        let sample = |x: f64, side: ProjectionSide| -> Sample {
            let pick = triples
                .iter()
                .copied()
                .filter(|&i| z[i] <= x && x <= z[i + 2])
                .collect::<Vec<_>>();
            let i = match (pick.len(), side) {
                (1, _) => pick[0],
                (_, ProjectionSide::Left) => pick[0],
                (_, _) => *pick.last().unwrap(),
            };
            let (z0, z1, z2) = (z[i], z[i + 1], z[i + 2]);
            let l = [
                (x - z1) * (x - z2) / ((z0 - z1) * (z0 - z2)),
                (x - z0) * (x - z2) / ((z1 - z0) * (z1 - z2)),
                (x - z0) * (x - z1) / ((z2 - z0) * (z2 - z1)),
            ];
            std::array::from_fn(|c| (0..3).map(|k| l[k] * v[i + k][c]).sum())
        };
        let breaks: Vec<f64> = (1..32)
            .step_by(2)
            .map(|k| k + 1)
            .flat_map(|k| (0..4).map(move |r| (r, k)))
            .filter(|&(_, k)| k < 32)
            .map(|(r, k)| z[r * 33 + k])
            .chain([0., EDGES[1], EDGES[2]])
            .collect();
        let callable = project_guided_field(
            &b,
            0.,
            GuidedProjectionInput {
                wavelength_cm: WAVELENGTH_CM,
                support_cm: [z[0], *z.last().unwrap()],
                interfaces_cm: &breaks,
                sample: &sample,
            },
            1e-10,
            FieldRecoverySettings::default(),
        )
        .unwrap();
        let worst = tabulated
            .right_hand_side
            .iter()
            .zip(callable.right_hand_side.iter())
            .map(|(a, c)| (a - c).norm() / c.norm().max(1.))
            .fold(0., f64::max);
        assert!(
            worst < 1e-8,
            "{pol:?}: right-hand sides differ by {worst:.1e}"
        );
    }
}

#[test]
fn ill_posed_data_are_refused() {
    let b = basis(Polarisation::TransverseElectric);
    let project = |r: Reconstruction<'_>, wavelength_cm: f64| {
        project_guided_tabulated(
            &b,
            0.,
            TabulatedField {
                wavelength_cm,
                reconstruction: r,
            },
            1e-10,
            FieldRecoverySettings::default(),
        )
        .map(|_| ())
    };
    let invalid = |r: Result<(), TabulatedProjectionError>, needle: &str| match r {
        Err(TabulatedProjectionError::Invalid(m)) => assert!(m.contains(needle), "{m}"),
        other => panic!("expected refusal mentioning {needle:?}, got {other:?}"),
    };
    let v = [[Complex::ONE; 6]; 5];
    // An interface (0.5 cm) strictly between samples.
    invalid(
        project(
            Reconstruction::Linear {
                positions_cm: &[0.1, 0.3, 0.6, 0.7, 0.75],
                values: &v,
            },
            1.,
        ),
        "interface at 0.5",
    );
    // Decreasing positions; a triple position.
    invalid(
        project(
            Reconstruction::Linear {
                positions_cm: &[0.1, 0.2, 0.15, 0.3, 0.4],
                values: &v,
            },
            1.,
        ),
        "decrease",
    );
    invalid(
        project(
            Reconstruction::Linear {
                positions_cm: &[0.1, 0.2, 0.2, 0.2, 0.4],
                values: &v,
            },
            1.,
        ),
        "more than twice",
    );
    // A quadratic run with an odd number of intervals.
    invalid(
        project(
            Reconstruction::Quadratic {
                positions_cm: &[0.05, 0.1, 0.2, 0.3],
                values: &v[..4],
            },
            1.,
        ),
        "odd",
    );
    // Length mismatch, non-finite values, and the wrong wavelength.
    invalid(
        project(
            Reconstruction::Linear {
                positions_cm: &[0.1, 0.2],
                values: &v,
            },
            1.,
        ),
        "positions for",
    );
    let mut bad = v;
    bad[1][0] = Complex::new(f64::NAN, 0.);
    invalid(
        project(
            Reconstruction::Linear {
                positions_cm: &[0.05, 0.1, 0.2, 0.3, 0.4],
                values: &bad,
            },
            1.,
        ),
        "finite",
    );
    invalid(
        project(
            Reconstruction::CellAverage {
                edges_cm: &[0.1, 0.2, 0.3],
                values: &v[..2],
            },
            0.9,
        ),
        "wavelength",
    );
    // A cell straddling the interface at 0.5 cm.
    invalid(
        project(
            Reconstruction::CellAverage {
                edges_cm: &[0.1, 0.45, 0.55],
                values: &v[..2],
            },
            1.,
        ),
        "interface at 0.5",
    );
}

/// A walled modal basis: a superposition of its normalised modes tabulated
/// wall to wall is recovered under the unconjugated pairing.
#[test]
fn modal_basis_superposition_is_recovered() {
    let (a, gap) = (0.35, 0.45);
    let stack =
        Stack::from_analytical_materials(Constant::dielectric(2.25), Constant::dielectric(2.25))
            .analytical_layer(Constant::dielectric(4.), Length::centimetres(2. * a))
            .left_termination(Wall::new(
                WallKind::PerfectElectric,
                Length::centimetres(-gap),
            ))
            .right_termination(Wall::new(
                WallKind::PerfectElectric,
                Length::centimetres(2. * a + gap),
            ))
            .finalise();
    let k = TAU;
    let request = ModalBasisRequest::new(
        Length::centimetres(1.),
        ModeFamily::Polarised(Polarisation::TransverseElectric),
        ModalWindow::forward(2.1 * k, 3. * k, 0.05 * k),
    );
    let basis = modal_basis_in_window_with(&Scatter2::new(), stack, request).unwrap();
    let n = basis.modes.len();
    assert!(n >= 3);
    let coeff: Vec<Complex> = (0..n)
        .map(|m| Complex::new(1. / (1. + m as f64), 0.3))
        .collect();
    // Quadratic data, 64 intervals per region, interfaces duplicated.
    let regions = [[-gap, 0.], [0., 2. * a], [2. * a, 2. * a + gap]];
    // Quadratic data converge at fourth order here: 5.7e-6 at 64 intervals,
    // 3.6e-7 at 128, 2.2e-8 at 256.
    let intervals = 128;
    let (mut z, mut v) = (vec![], vec![]);
    for (r, [lo, hi]) in regions.into_iter().enumerate() {
        let local: Vec<f64> = (0..=intervals)
            .map(|i| (hi - lo) * i as f64 / intervals as f64)
            .collect();
        let unit = LengthUnit::Centimetre;
        let sampling = match r {
            0 => FieldSampling::new().left_exterior(ExteriorSampling::distances_in(
                local.iter().rev().copied(),
                unit,
            )),
            1 => FieldSampling::new().layer(0, LayerSampling::offsets_in(local.clone(), unit)),
            _ => FieldSampling::new()
                .right_exterior(ExteriorSampling::distances_in(local.clone(), unit)),
        };
        let mut f = vec![[Complex::ZERO; 6]; intervals + 1];
        for (m, mode) in basis.modes.iter().enumerate() {
            let s = mode
                .fields_with(Scatter2::new(), &sampling, basis.request.recovery)
                .unwrap();
            for (i, x) in s.iter().enumerate() {
                for c in 0..6 {
                    f[i][c] += coeff[m] * x[c];
                }
            }
        }
        z.extend(local.iter().map(|x| lo + x));
        v.extend(f);
    }
    let p = basis_projection_tabulated(
        &Scatter2::new(),
        &basis,
        0.,
        TabulatedField {
            wavelength_cm: 1.,
            reconstruction: Reconstruction::Quadratic {
                positions_cm: &z,
                values: &v,
            },
        },
        1e-10,
    )
    .unwrap();
    let s = p.solution.expect("full rank");
    let worst = coeff
        .iter()
        .zip(s.coefficients.iter())
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max);
    eprintln!(
        "modal: {intervals} intervals, coefficients off by {worst:.2e}, gram defect {:.1e}",
        p.gram_defect
    );
    assert!(worst < 1e-6, "coefficients off by {worst:.1e}");
    let residual = s.relative_residual.unwrap();
    eprintln!("modal: relative residual {residual:.2e}");
    // The residual compares the reconstructed F with Σ a f at the quadrature
    // nodes: it is the pointwise quadratic interpolation error, third order,
    // not the superconvergent coefficient error.
    assert!(residual < 1e-4, "relative residual {residual:.1e}");
    assert!(p.gram_defect < 1e-9, "gram defect {:.1e}", p.gram_defect);
}
