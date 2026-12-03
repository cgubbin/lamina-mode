# Tutorials

These are worked calculations, with complete source files and figures you can regenerate. Start near the top if you are new to the API; choose by application if you already have a problem in mind.

## Learn the modal workflow

1. [Guided fields and thickness sensitivity](slab.md). Find a slab mode, sample its field and check its derivative against an independent calculation.
2. [Track and characterise modes](mode-tracking.md). Follow interacting guides through a geometry sweep, inspect where the power goes, and calculate group index and field sensitivities.
3. [Follow hybrid dispersion branches](hybrid-continuation.md). Compare continuation of a seeded mode with a wavelength sweep that counts the full guided basis at each station.
4. [Rotated anisotropy](anisotropy.md). Move beyond TE/TM separation and inspect all six components of hybrid fields.

## Polar materials and polaritons

- [Lossy surface phonon polariton](sic.md): complex propagation constant, attenuation and a Lorentz material model.
- [Coupled film polaritons](film-polaritons.md): even/odd branches, field parity and the thick-film limit.
- [Cavity polaritons](cavity-polaritons.md): lower/upper branches, a cavity control and independent standing-wave dispersion.

## Advanced dispersion and open resonances

- [Rotated hyperbolic polaritons](rotated-hyperbolic.md): an indefinite hBN tensor, hybrid fields and an independent Maxwell matching calculation.
- [Zero group velocity and folds](stopped-light.md): continue through a turning point and compare forward/backward energy transport.
- [QNMs and pole normalisation](qnm-normalisation.md): outgoing complex frequencies, field reconstruction, Green residues and a Bragg-defect design example.
- [Full tensors and observable derivatives](full-tensor-observables.md): independent epsilon/mu tensors, polarisation conversion, absorption rates and a second-order response example.

## Multilayer design

- [Compare physical layers and independent controls](layer-design.md): isotropic and anisotropic filters, shared bilayers, supercells and free thicknesses.
- [Compose quantities and constraints](design.md): complete Rust Bragg and slab examples using the design interfaces.

Each tutorial gives the assumptions needed to interpret its result. If you want the derivation before the code, the [modal guide](../guides/modes.md) and [tracking guide](../guides/tracking.md) cover the common ideas.
