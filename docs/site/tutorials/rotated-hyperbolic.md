# Rotated hyperbolic phonon polaritons

The previous anisotropy example has positive principal permittivities. Here we use a 100 nm hBN film in air in its upper Reststrahlen band, where the in-plane permittivity is negative and the optic-axis permittivity positive. Tilting that optic axis changes the confined polariton substantially and introduces hybrid field components.

![Rotated hyperbolic dispersion and fields](../assets/rotated-hyperbolic.png)

[Open the full-size figure](../assets/rotated-hyperbolic.png).

The frequency is the spectroscopic wavenumber $\tilde\nu=1501\ {\rm cm}^{-1}$, so $k_0=2\pi\tilde\nu$. The film is described by independent Lorentz responses on its ordinary and extraordinary axes:

$$
\varepsilon_j(\tilde\nu)=\varepsilon_{\infty,j}
\left[1+\frac{\tilde\nu_{{\rm LO},j}^2-\tilde\nu_{{\rm TO},j}^2}
{\tilde\nu_{{\rm TO},j}^2-\tilde\nu^2-i\gamma_j\tilde\nu}\right].
$$

| Axis | epsilon-infinity | TO (cm⁻¹) | LO (cm⁻¹) | Damping used here |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 4.87 | 1370 | 1610 | 0 |
| Extraordinary | 2.95 | 780 | 830 | 0 |

These are the hBN phonon parameters used by the existing public examples/tests, with damping removed for a clean bound-mode reference. The optic axis is tilted from 0 to 24 degrees from the layer normal, at azimuth 45 degrees. This changes the full stack-frame tensor; it is not an azimuthal rotation of an axisymmetric tensor about its own optic axis.

## Use an explicit characteristic search

The positive-definite guided-enumeration route is not eligible for this indefinite material. The Rust example instead builds `PropagationProblem::with_backend` with `Channel::Coupled` and Scatter4, places an explicit conformal rectangle near the selected branch and counts/refines its root. Transfer4 supplies a same-geometry comparison where this thin film remains numerically well behaved.

The neighbouring orientation supplies the next target window. This is a targeted sweep of one branch, not a claim to enumerate the entire high-wavevector hyperbolic ladder. One-degree steps keep this branch inside its local search window.

At zero tilt the effective index is about 31.37295. It falls to about the low twenties over this tilt range. The field panel uses 12 degrees and shows all components returned by the coupled profile. The stored profile has unit signed longitudinal power; electric and magnetic components are separately rescaled for display. Rust stores the magnetic components as $Z_0\mathbf H$ in this field representation.

## Independent Maxwell check

The companion Python script assembles Maxwell's equations in a different tangential ordering, eliminates Ez, exponentiates that generator and matches outgoing vacuum waves across the film. It checks the smallest singular value of that boundary matrix, independently corrects the root, and uses a one-percent beta offset as a negative control.

All 25 orientations agree with the independently corrected roots within $1.2\times10^{-14}$ relative in this run. At 12 degrees it also propagates the returned boundary field with the independent Maxwell operator and checks every electric and magnetic component, including the small Ey component shown on a logarithmic scale. The script checks that the tensor remains indefinite and its longitudinal entry stays away from zero. Reversing the tilt in this symmetric surrounding geometry supplies a mirror control; Transfer4 and Scatter4 agree to the checked $10^{-8}$ tolerance.

## Run it

Download the [Rust example project](../examples/lamina-rust-examples.zip) and [plot_hyperbolic.py](../examples/plot_hyperbolic.py):

```sh
cargo run --release --locked --example rotated_hyperbolic -- results/rotated-hyperbolic-results
python -m pip install scipy==1.16.3 numpy==2.4.4 matplotlib==3.10.5
python plot_hyperbolic.py results/rotated-hyperbolic-results --output-dir figures
```

[Root data](../assets/rotated-hyperbolic.csv) · [Independent checks](../assets/rotated-hyperbolic-checks.json) · [Field components](../assets/rotated-hyperbolic-fields.csv).

This local, lossless model does not include spatial dispersion or a microscopic large-wavevector cutoff. The finite branch window and the chosen material model remain part of the calculation.
