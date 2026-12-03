# Multilayer design: physical layers and independent controls

A longer stack and a larger design space are different choices. Repeating a bilayer can produce many physical layers controlled by just two thicknesses. A supercell relaxes that constraint; independent thicknesses permit aperiodic designs.

This example compares isotropic and rotated anisotropic stacks under a common spectral objective. It uses 8 or 12 physical layers, with 2 shared thicknesses, a 4-layer supercell, or every thickness independent. **Orientations are fixed; this study optimises thickness only.**

![Layer-design comparison](../assets/layer-design-comparison.png)

[Open the full-size figure](../assets/layer-design-comparison.png).

## The same objective and bounds

The surrounding medium is air, illumination is normal incidence, and reflectance is averaged over two orthogonal incident polarisations, including both outgoing polarisations. The target is a smooth reflecting band centred on 1550 nm:

```text
R_target(lambda_nm) = exp(-((lambda_nm - 1550)/180)^8)
J = mean[(R(lambda) - R_target(lambda))^2]
```

The objective wavelengths are 1200, 1325, 1450, 1550, 1650, 1775 and 1900 nm. A separate 5 nm grid displays the full spectrum and checks behaviour between objective samples. All layers are lossless in this illustrative model; R + T must equal one.

| Family | High-index layer | Low-index layer | Orientation |
| --- | --- | --- | --- |
| Isotropic | n = 2.1 | n = 1.45 | Isotropic |
| Anisotropic | Uniaxial n_o = 2.0, n_e = 2.3 | Isotropic n = 1.45 | theta = 60 degrees; high layers alternate phi = +45 and -45 degrees |

The anisotropic high layers mix the two incident polarisation channels. Their principal permittivities are rotated into the stack frame; a scalar effective index is not substituted. Both model families use the coupled Scatter4 backend in this comparison, giving the same evaluation path. This does not benchmark the faster specialised isotropic Scatter2 path against Scatter4.

## Sharing map

The nominal thicknesses are 1550/(4*2.1) = 184.52381 nm for high layers and 1550/(4*1.45) = 267.24138 nm for low layers, including the anisotropic starting geometry. For N physical layers and M independent variables:

```text
d_i = d_i,nominal + 10 nm * x_(i mod M)
-6 <= x_j <= 6
```

| N physical layers | M independent thickness variables | Meaning |
| --- | --- | --- |
| 8 or 12 | 2 | Shared high/low thicknesses across the stack |
| 8 or 12 | 4 | Repeated four-layer supercell |
| 8 | 8 | Every layer independent |
| 12 | 12 | Every layer independent |

These dimensions count thicknesses only. There are no variable material parameters or optic-axis angles in the variable count. Increasing N also increases the overall device thickness; this is not a fixed-volume comparison.

The gradient follows the shared-variable chain rule:

```text
dJ/dx_j = 10 nm * sum_(i mod M = j) dJ/dd_i
```

Core computes the physical thickness derivatives of the coupled Jones response. The example composes the power objective and sharing map, then supplies their value/gradient to an external optimiser. The [Bragg design tutorial](design.md) shows the corresponding typed provider, objective and constraint composition with lamina-design.

## Bounded optimisation results

Each stage uses SciPy L-BFGS-B, at most 25 iterations and the same bounds/tolerances. For each fixed family and N, the two-variable result seeds the four-variable run, which seeds the fully independent run by expanding the sharing map. The results therefore show a reproducible nested workflow, not independent equal-total-budget competitions. A feasible seed is retained if a local run fails to improve it.

| Family | Physical layers | Independent thicknesses | Objective MSE | Dense-grid MSE | Iterations | Termination | Stage time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| isotropic | 8 | 2 | 0.147223 | 0.140867 | 9 | converged | 0.226 |
| isotropic | 8 | 4 | 0.099479 | 0.085179 | 10 | converged | 0.233 |
| isotropic | 8 | 8 | 0.097783 | 0.083640 | 8 | converged | 0.256 |
| isotropic | 12 | 2 | 0.112959 | 0.130906 | 14 | converged | 0.459 |
| isotropic | 12 | 4 | 0.100763 | 0.119115 | 6 | converged | 0.343 |
| isotropic | 12 | 12 | 0.048031 | 0.039707 | 13 | converged | 0.621 |
| anisotropic | 8 | 2 | 0.145900 | 0.139389 | 9 | converged | 0.249 |
| anisotropic | 8 | 4 | 0.097926 | 0.084031 | 8 | converged | 0.250 |
| anisotropic | 8 | 8 | 0.096973 | 0.083204 | 8 | converged | 0.301 |
| anisotropic | 12 | 2 | 0.114114 | 0.118776 | 14 | converged | 0.620 |
| anisotropic | 12 | 4 | 0.063230 | 0.044416 | 15 | converged | 0.723 |
| anisotropic | 12 | 12 | 0.055852 | 0.040918 | 15 | converged | 0.466 |

More independent thicknesses reduce the retained objective in these nested runs. The spectra also show where extra freedom improves the band shape and where finite layers still limit the fit. Anisotropy is not uniformly superior: these are different material families and local optimisation paths. No global optimum or manufacturing-yield guarantee follows.

Timing includes Python process orchestration and objective/gradient evaluations on the recorded host, excludes compilation and the final dense spectrum, and is reported per stage rather than cumulatively across its inherited seeds. Exact hardware/software metadata, termination messages, call counts, final thicknesses and spectra are in the [JSON results](../assets/layer-design-comparison.json) and [summary CSV](../assets/layer-design-summary.csv).

This first-order runner seeds each physical layer in turn, even when thicknesses are shared. One objective/gradient evaluation performs `7*N` scattering solves. Smaller M reduces the engineering search dimension but does not reduce that physical-derivative solve count in this example. These measured costs are not adjoint-scaling claims.

## Run the comparison

Download the [complete Rust project](../examples/lamina-rust-examples.zip), unpack it and build the example:

```sh
cargo build --release --locked --example layer_design_compare
./target/release/examples/layer_design_compare check
```

Download [compare_layer_design.py](../examples/compare_layer_design.py), install its optional optimiser/plotting dependencies, and run:

```sh
python -m pip install scipy==1.16.3 numpy==2.4.4 matplotlib==3.10.5
python compare_layer_design.py ./target/release/examples/layer_design_compare --output-dir results --maxiter 25
```

The library examples do not require SciPy; it is this consumer's external optimisation policy.

The `check` command independently compares objective directional derivatives with centred finite differences, verifies that shared-variable gradients equal the sums of independent-layer gradients, checks conservation, and compares Transfer4 against Scatter4 for these moderate thicknesses. The observed directional discrepancies are about 1.7e-11 absolute in both material families. For thick/strongly absorbing structures, do not assume a transfer calculation remains a reliable reference.

Use denser/adaptive objective sampling and convergence studies for an application-specific filter. A seven-point objective is a bounded demonstration, not a guarantee on every wavelength between samples.
