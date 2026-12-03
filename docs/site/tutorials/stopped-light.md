# Follow a branch through zero group velocity

Near a turning point, asking for beta at each successive frequency becomes a poor way to describe a perfectly smooth dispersion curve. The slope $d\beta/d\omega$ diverges. A frequency-stepped root search can stop even though the physical branch continues.

This example uses the fundamental TM mode of a lossless 100 nm hBN film in air, close to the top of the lower Reststrahlen band. It follows the same branch from forward to backward energy transport.

![A fold and the group velocity on either side](../assets/stopped-light.png)

## Why change coordinates?

On $F(k_0,\beta)=0$,

$$
\frac{v_g}{c}=\frac{dk_0}{d\beta}=-\frac{F_\beta}{F_{k_0}}.
$$

A regular lossless fold has $F_\beta=0$ and $F_{k_0}\ne0$. The curve has a finite tangent

$$
(dk_0,d\beta)\ \propto\ (F_\beta,-F_{k_0})
$$

even though beta is no longer a single-valued smooth function of frequency. `continue_through_folds_with` chooses the control coordinate along this curve, counts the local roots and corrects the next station. It does not merely relax a root tolerance until a point is returned.

The ordinary `continue_with` calculation stops at about 829.076506 cm⁻¹. Fold-aware continuation reaches the backward side, with 144 accepted stations and a located fold at

$$
\tilde\nu_*=829.076763814\ {\rm cm}^{-1},
\qquad \beta_*=0.724115793\ {\rm \mu m}^{-1}.
$$

A separate scalar film calculation solves the even-TM boundary equation and its analytic beta derivative simultaneously. It finds 829.0767638140434 cm⁻¹ and agrees with the traced fold to about $10^{-13}$ cm⁻¹ in this run; the rounded public benchmark is 829.076764 cm⁻¹. These digits compare two solutions of the same idealised constitutive model; they do not imply that the material parameters are known to that precision.

Accepted points on either side have opposite slopes and signed longitudinal powers +1 and −1 W/m. This narrow, near-fold run uses beta-controlled frequency corrections; the recorded controls make that choice visible.

## Forward phase does not always mean forward energy

The companion checks use positive beta in both hBN bands:

| Spectroscopic wavenumber | Effective index | Group index | Signed unit power |
| --- | ---: | ---: | ---: |
| 801 cm⁻¹ | 40.97284 | −1520.04063 | −1 W/m |
| 1501 cm⁻¹ | 31.37295 | 453.66286 | +1 W/m |

The negative group index in the lower band agrees with the independent energy-velocity estimate. The phase advances along positive x while the power flows the other way. This is the sense of a backward wave here.

Exactly at zero power, unit-power normalisation is singular. The example normalises and checks the accepted points on the two sides; it does not assign a finite unit-power field at the fold. A beta-root can also become multiple at this turning point while the frequency-root remains simple. That alone is not evidence of an exceptional point.

## Run the example

```sh
cargo run --release --locked --example stopped_light -- results/stopped-light-results
```

Use the [downloadable Rust project](../examples/lamina-rust-examples.zip). [Trace data](../assets/stopped-light.csv), [fold evidence](../assets/stopped-light.json) and [energy-flow checks](../assets/hyperbolic-energy-flow.csv) are retained. The shared [advanced plotter](../examples/plot_advanced.py) regenerates the figure from the result directories.

Download [check_stopped_light.py](../examples/check_stopped_light.py) for the independent film check:

```sh
python check_stopped_light.py results/stopped-light-results/stopped-light.json --output fold-independent.json
```

It requires SciPy, NumPy and the same Python environment as the other independent checks. [Recorded comparison](../assets/stopped-light-independent.json).

Zero slope at a lossless monochromatic turning point does not by itself demonstrate broadband pulse storage or usable delay in an absorbing device.

The material model is the same lossless hBN Lorentz model as in the [hyperbolic tutorial](rotated-hyperbolic.md). In a lossy system, a zero of $d\operatorname{Re}\omega/d\beta$ is a different observable: retain the imaginary-frequency slope too, and do not identify it automatically with zero energy velocity.

To plot the calculation groups present in your result directory, download [plot_advanced.py](../examples/plot_advanced.py), install NumPy/Matplotlib and run:

```sh
python plot_advanced.py results --output-dir figures
```
