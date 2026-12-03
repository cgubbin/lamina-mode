# Multilayers and differentiable design — Rust

Download the complete [Rust example project](../examples/lamina-rust-examples.zip), unpack it, and run from its directory:

```sh
cargo run --locked --example first_result
cargo run --locked --example multilayer > multilayer.csv
cargo run --locked --example bragg_design
cargo run --locked --example slab_design
```

Use Rust 1.94 or newer. Dependencies are published registry packages: core 0.2.2, mode 0.3.0, design 0.1.0 and units 0.1.1. The download contains all adapter source and a lockfile; no sibling repositories are required.

## A four-period dielectric mirror

The spectrum uses air surroundings, alternating refractive indices 2 and 1.45, and quarter-wave thicknesses at 1550 nm (193.75 and 267.24138 nm). The eight finite layers are lossless, at normal incidence. `multilayer` evaluates 101 wavelengths from 1000 to 2000 nm using Scatter2, compares R and T with an independent characteristic-matrix calculation, and checks conservation.

![Four-period mirror spectrum](../assets/multilayer.png)

Regenerate the figure with [plot_multilayer.py](../examples/plot_multilayer.py):

```sh
python plot_multilayer.py multilayer.csv --output multilayer.png
```

[CSV data](../assets/multilayer.csv) · [Source](../examples/rust/examples/multilayer.rs)

## Shared variables and fabrication constraints

The Bragg example maps two dimensionless independent variables to the thicknesses shared by all high-index and all low-index layers. One unit of either variable is a 10 nm thickness change. The objective is mean-square reflectance error relative to 0.95 at five wavelengths: 1350, 1450, 1550, 1650 and 1750 nm.

At the nominal design, expected output is:

```text
Bragg mean-square reflectance error=0.07475970969469911, gradient=[0.010879178082514929, 0.006242360068605785]
fabrication feasible=true, solver calls=9
```

The gradient is with respect to the scaled independent variables, not per metre. Feasibility describes the example's specified bounds/constraints, not a statistical fabrication-yield claim.

The example adapter's `LayerLayout::repeated(layers, motif)` controls sharing: motif 2 shares bilayer thicknesses, motif equal to the layer count frees every layer, and a larger dividing motif describes a supercell. Its `ThicknessBinding` also supports fixed layers. These helpers live in the example adapter; they are not additional solver types exported by lamina-design.

Read the [Bragg adapter](../examples/rust/examples/support/bragg.rs) for the complete parameter map, typed quantity keys, provider and constraints. Physical thickness/material perturbations remain owned by the electromagnetic solver.

## A guided slab objective

`slab_design` evaluates the effective index and confinement of the 300 nm slab at 1550 nm, composing their sensitivities into an objective and constraints:

```text
neff=1.558750194852056, confinement=0.6969203810435092
objective=0.010982878900591587, gradient=[-0.006677708839845722], feasible=true
```

See the complete [slab adapter](../examples/rust/examples/support/slab.rs). The [Python slab tutorial](slab.md) gives an independent dispersion and sensitivity check for this geometry.

## Using an external optimiser

These examples perform evaluations. Pass their objective/gradient and constraint results to an optimiser of your choice. The design layer does not silently substitute missing Hessian entries, prescribe penalties or choose optimisation algorithms.

The existing [CO2 filter demonstration](https://github.com/cgubbin/lamina-design/blob/d0b276240e81a20e10ed8450bb7c2452e0f8a0c4/examples/co2_filter.rs) targets two idealised transmission bands with out-of-band suppression using ideal material models. It illustrates an engineering objective; it is not a calibrated CO2 spectrum match, gas retrieval model, fabricated device or robustness guarantee.

For actual bounded optimisation across isotropic/anisotropic stacks and different numbers of independent layer thicknesses, see the [multilayer design comparison](layer-design.md).
