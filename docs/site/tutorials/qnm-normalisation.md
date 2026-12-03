# An outgoing QNM and its residue

Here we find an open-cavity pole, normalise its field in the frequency coordinate, and check the result against a separately constructed Green function. The field grows in the exterior; the residue remains well defined.

![QNM fields, residue convergence and normalisation controls](../assets/qnm-normalisation.png)

[Open the full-size figure](../assets/qnm-normalisation.png).

## A cavity with an exact pole

The benchmark is a layer of relative permittivity 4 and thickness 0.3 cm, between exteriors of relative permittivity 1 and 2.25. Permeability is one, beta is zero and the mode is TE. These deliberately simple dimensions make the analytic reference transparent; this is a scale-free nondispersive benchmark, not a model of a particular optical device.

The round-trip condition gives

$$
k_p=\frac{\pi}{0.6}-i\frac{\ln 21}{1.2}
=5.235987756-2.537102031i\ {\rm cm}^{-1}.
$$

The complete example discovers/refines this outgoing complex-frequency pole using the public frequency problem, then applies:

```rust
let mode = point.normalize_with(
    Scatter2::new(),
    PoleVariable::K0AtFixedBeta,
    AnalyticAssumption::CallerAssumedHolomorphicPoleFree,
    Default::default(),
    FieldRecoverySettings {
        characteristic_limit: 1e-5,
        ..Default::default()
    },
)?;
let fields = mode.fields(&sampling)?;
```

The [complete source](../examples/rust/examples/qnm_cavity.rs) supplies the stack, search, sampling and checks. Helper sources in the download are part of the example, not additional public library APIs.

## Check what the normalisation predicts

The normalised field product at two specified positions predicts the scalar Green residue. Independently, contour quadrature evaluates

$$
R_G=\frac{1}{2\pi i}\oint G(\zeta)\,d\zeta.
$$

In this run, the prediction and contour agree to about $5.3\times10^{-13}$ relative error. The centre panel shows how the independent Green function approaches its principal part as the spectral offset shrinks.

At the very smallest offsets the error rises again: finite root accuracy and floating-point cancellation are amplified close to the pole. Shrinking a contour or spectral offset indefinitely is not an accuracy strategy.

The third panel uses the same cavity and deliberately changes the normalisation: a conjugated product or omitted boundary terms gives a large residue error. A small residual of the modal equation would not detect either mistake. The [normalisation guide](../guides/qnms.md) derives the factor and its spectral-coordinate dependence.

## Run it and inspect the evidence

From the [Rust example project](../examples/lamina-rust-examples.zip):

```sh
cargo run --release --locked --example qnm_cavity -- results/qnm-cavity-results
cargo run --release --locked --example pole_normalization -- --suite quick --output results/qnm-advanced-evidence
```

Use a fresh output directory for the second command. The existing quick suite checks twelve cases, including TE/TM cavity poles, spatial/temporal surface-plasmon poles, film modes and dispersive electric/magnetic cases. It checks residues, contours, seed-gauge invariance, exterior partitioning, backend agreement and appropriate negative controls.

[Field data](../assets/qnm-cavity-fields.csv) · [Cavity residue data](../assets/qnm-cavity.json) · [Twelve-case evidence](../assets/qnm-validation/cases.csv) · [Residue convergence](../assets/qnm-validation/convergence.csv).

## Use a pole as a design coordinate

The supplied `bragg_defect_tuning` example places a lossy defect between unequal quarter-wave mirrors. It compares moving the tracked pole to a target frequency with directly maximising transmission at that target:

```sh
cargo run --release --locked --example bragg_defect_tuning
```

The layers have mirror indices 2.10 and 1.45, four periods on the incident side and five on the exit side, with a defect epsilon of $2.25+0.035i$. The reference wavelength is 1 cm and the target is $k_0=6.36\ {\rm cm}^{-1}$; the example is again a stated ideal material model.

For this existing benchmark, pole tuning gives transmission about 0.420885 and direct tuning about 0.420907. The remaining power split shows that absorption, about 0.575, is the main limit. The tracked pole is therefore useful as a tuning coordinate, while the direct observable remains the test of the design outcome. [Executed output](../assets/bragg-defect-results.txt).

The initial search reconciles the pole count in its finite region. Later local corrections track the selected branch; they do not by themselves establish complete coverage of every changed design. No global optimum or general multi-pole design guarantee is inferred from this one example.

To plot the calculation groups present in your result directory, download [plot_advanced.py](../examples/plot_advanced.py), install NumPy/Matplotlib and run:

```sh
python plot_advanced.py results --output-dir figures
```
