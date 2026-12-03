# Getting started

There are two good ways into Lamina. Choose Python if you want to find modes and inspect their fields. Choose Rust if you want direct access to the planar response solvers or the engineering design layer. Both use the same underlying electromagnetic physics.

## Start with a physical result

[**Python: find your first guided mode**](python.md) — install the published wheel, define a 300 nm slab and calculate its effective index and thickness sensitivity. No source checkout is needed.

[**Rust: calculate reflection and transmission**](rust.md) — create a small Cargo project using published crates, define a film and calculate its power response.

Neither route requires a checkout of the whole ecosystem. The examples state their package versions and units so you can reproduce the result before changing the geometry.

## Then build up the calculation

Once the first example works, follow the [guided-field tutorial](../tutorials/slab.md). It adds field sampling and compares the result with the familiar slab dispersion relation. Then try [tracking and characterisation](../tutorials/mode-tracking.md), where two interacting guides exchange their field localisation as one thickness changes.

If you already know the physics and want to see the range of calculations, go straight to the [showcase](../showcase/index.md). For the mathematical connection between a search, a mode and a modal basis, read [the modal problem](../guides/modes.md).

## Units to keep in mind

Python lengths and wavelengths are in metres; beta is in rad/m. A bare scalar material is a relative permittivity, while `Layer.from_index` accepts a refractive index. Rust uses typed quantities and explicit coordinate units. These distinctions are easy to miss when copying numbers from a paper, so the [conventions](../conventions.md) are worth reading before starting a new model.
