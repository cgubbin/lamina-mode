# Cavity phonon polaritons

A dispersive polar material inside a cavity couples the electromagnetic standing wave to its material oscillator. For a fixed standing-wave order, the resulting dispersion has lower and upper polariton branches rather than the single branch of a nondispersive cavity.

![Cavity polariton branches and field profiles](../assets/cavity-polaritons.png)

The example is a 4 micrometre Lorentz-SiC layer bounded at z = 0 and z = d by perfect electric conductors. It is planar and translation invariant along x and y. We vary the in-plane propagation constant beta; the normal standing-wave order is one. The cavity is fully filled, with epsilon-infinity 6.7, TO frequency 23.79 THz and LO frequency 29.07 THz. Damping is zero.

Download [cavity_polaritons.py](../examples/cavity_polaritons.py) and run:

```sh
python cavity_polaritons.py --output-dir results
```

Use the same published Python package and plotting dependencies as the other Python tutorials.

## What Lamina computes

The stack uses the current wall and material APIs:

```python
stack = lamina.Stack(
    left=1.0,
    layers=[lamina.Layer(material, d)],
    right=1.0,
    left_termination=lamina.Wall("pec", 0.0),
    right_termination=lamina.Wall("pec", d),
)
```

With both sides closed, a `BetaWindow` names a rectangle of the complex beta plane. `modal_basis(stack, wavelength, "TE", window)` returns the corresponding counted discrete beta modes and their fields.

For the figure, an independent closed-cavity dispersion supplies sample frequencies and target search windows. Lamina then solves for beta at each sample frequency; the markers use those returned beta roots. This is a value-level modal dispersion check, not a complex-frequency search or a fit to transmission peaks.

## Independent cavity dispersion

For the first TE standing wave, `q_z = pi/d`. Maxwell's equation gives:

```text
beta^2 + (pi/d)^2 = epsilon(omega) * (omega/c)^2
epsilon(omega) = epsilon_inf + delta_epsilon / (1 - (omega/omega_TO)^2)
```

Define `X = (omega/omega_TO)^2` and `Q^2 = [beta^2+(pi/d)^2]/k_TO^2`. The independently derived reference is the quadratic:

```text
epsilon_inf*X^2 - (epsilon_inf + delta_epsilon + Q^2)*X + Q^2 = 0
```

Both physical positive roots are retained. The lower branch lies below the TO oscillator, and the upper branch above the longitudinal frequency. They avoid the intersection of the uncoupled cavity and oscillator dispersions. The script separately solves the nondispersive epsilon-infinity cavity as a control; it does not count the extra algebraic oscillator factor at zero coupling as an electromagnetic mode.

For every marker, the Lamina beta must match the independent relation within 1e-8 relative error. Both reconstructed fields must satisfy the PEC boundaries within 1e-7 relative amplitude and agree with the independent `sin(pi*z/d)` standing-wave shape. Their spatial shapes coincide in a uniformly filled ideal cavity even though their frequencies and material responses differ. Equal plotted shapes do not mean the two polariton modes are identical.

## Scope of the result

This is a classical Maxwell–Lorentz cavity-polariton calculation. The perfect mirrors give a clean, reproducible reference without radiation leakage. Zero damping omits material loss. The plotted frequencies extend outside the named SiC record’s quoted Reststrahlen interval. The oscillator is an illustrative constitutive model here, not a validated material fit over the entire plot.

No measured strong-coupling criterion, finite-metal linewidth, quantum occupation, Hopfield coefficient or three-dimensional mode volume is inferred.

For open cavities and complex frequencies, Lamina's Rust frequency/QNM route provides different boundary, pole-normalisation and residue contracts. See [how the mode system works](../guides/modes.md) rather than interpreting a driven spectral maximum as a pole.

[Calculation data](../assets/cavity-polaritons.json).
