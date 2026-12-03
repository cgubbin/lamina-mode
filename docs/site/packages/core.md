# lamina-core: Planar electromagnetic response

Build ordered planar stacks and evaluate transfer or scattering formulations. Specialised scalar/separable and coupled tensor solvers preserve efficient small-matrix calculations. Public physical perturbations describe changes in material response and geometry.

Start with the [complete Rust thin-film example](../getting-started/rust.md) and [multilayer spectrum](../tutorials/design.md). Choose scattering for strongly evanescent structures; transfer matrices can become poorly conditioned for thick absorbing layers. Consult the specific solver's support and error contracts.

[Complete Rust API (0.2.2)](https://docs.rs/lamina-core/0.2.2/lamina_core/) · [Source](https://github.com/cgubbin/lamina-core)

See [full anisotropy and the kernels](../guides/full-anisotropy.md), [derivative propagation](../guides/derivatives.md) and the [full-tensor worked example](../tutorials/full-tensor-observables.md).
