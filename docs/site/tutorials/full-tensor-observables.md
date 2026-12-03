# Full tensors, polarisation conversion and observable derivatives

A rotated uniaxial dielectric is a useful introduction to anisotropy, but a general constitutive model has more freedom. Here epsilon and mu are both nondiagonal and do not share a principal-axis frame. We calculate the coupled response and carry a thickness derivative through to complex amplitudes and power absorption.

![Full tensor response and physical observable derivatives](../assets/full-tensor-observables.png)

## The structure and tensor input

A 300 nm film sits in air. The relative tensors, already in the stack frame, are

$$
\boldsymbol\varepsilon=
\begin{pmatrix}
3.8+0.06i&0.35&0.25\\
0.35&4.6+0.06i&0.30\\
0.25&0.30&5.2+0.06i
\end{pmatrix},\qquad
\boldsymbol\mu=
\begin{pmatrix}
1.15&0.04&0.02\\
0.04&1.05&0.03\\
0.02&0.03&1.10
\end{pmatrix}.
$$

The positive imaginary diagonal models absorption over this illustrative wavelength interval. It is a specified constant constitutive response, not a fit to a named material. The general matrices are supplied through `ConstantTensor::new(epsilon, mu)` and an identity orientation; they are not reduced to one extraordinary index.

The in-plane angular wavenumber is fixed at 15000 cm⁻¹ while wavelength runs from 1200 to 1900 nm. Thus the incidence angle varies with wavelength. The plotted power uses incoming eigen-wave 0 of the exterior basis and includes all outgoing channels. `t01` is one off-diagonal Jones transmission entry; its nonzero value shows polarisation conversion.

## Propagate the derivative into the observable

The derivative parameter is the film thickness, stored in nanometres. The example asks for first-order coupled evaluation, projects channel-aware power and Jones amplitudes, and retains the layer calculation to obtain absorption independently from the internal fields.

The checks compare:

- Transfer4 and Scatter4 values and first derivatives at 1550 nm;
- complex transmission-amplitude rates against centred differences;
- reflected/absorbed-power rates against independently reevaluated neighbouring thicknesses;
- layer absorption and its derivative against the external absorptance;
- both 4×4 kernels against Transfer2/Scatter2 on an eligible isotropic control, retaining both polarisations.

The current demonstration uses the released first-order channel projections. See [how derivative propagation works](../guides/derivatives.md) for the algebra and the complete source for the exact returned channel shapes.

## Second-order observable example

The companion scalar film calculation uses the public `evaluate_second(...).power(...)` response to return reflectance, its thickness derivative and curvature:

![Reflectance, derivative and curvature](../assets/observable-curvature.png)

The physical film has index 1.5 in air at 1550 nm. Both derivatives are propagated by the solver and checked against independent neighbouring evaluations; Transfer2 and Scatter2 agree. The second derivative includes the squared first-derivative term from differentiating a complex norm. It is not obtained by treating the power as a holomorphic amplitude.

## Run both calculations

From the [complete Rust project](../examples/lamina-rust-examples.zip):

```sh
cargo run --release --locked --example full_tensor_observables -- results/full-tensor-observables.csv
cargo run --release --locked --example observable_curvature -- results/observable-curvature.csv
```

Create the `results` directory first. The [advanced plotter](../examples/plot_advanced.py) can regenerate the figures. [Tensor response data](../assets/full-tensor-observables.csv) · [Curvature data](../assets/observable-curvature.csv).

For the material/kernel distinction, read [full anisotropy](../guides/full-anisotropy.md). For how these physical rates reach an engineering objective, see the [multilayer design comparison](layer-design.md).

To plot the calculation groups present in your result directory, download [plot_advanced.py](../examples/plot_advanced.py), install NumPy/Matplotlib and run:

```sh
python plot_advanced.py results --output-dir figures
```
