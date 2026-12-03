---
hide:
  - toc
---
<div class="lamina-kicker">Computational photonics</div>

# Waves, modes and layered materials

<div class="lamina-lead" markdown>

Lamina is a set of tools for working with electromagnetic waves in planar structures. Calculate a spectrum, find the modes behind it, look at their fields, and work out how they change when you change the structure.

</div>

[Get started](getting-started/index.md){ .md-button .md-button--primary }
[Explore the calculations](showcase/index.md){ .md-button }

## From a spectrum to a physical picture

A reflection dip tells you that something happened. Often the more useful questions are which mode caused it, where its field lives, and how that mode moves when you change a thickness or rotate an optic axis. The response, modal and design tools are intended to be used together.

<div class="grid cards" markdown>

- **Follow the modes**

    Find counted sets of guided modes, follow their branches, and calculate fields, power, group index and sensitivities.

    [Track two coupled guides](tutorials/mode-tracking.md)

- **Work with anisotropy**

    Specify full epsilon and mu tensors, or rotate dispersive principal-axis models, and solve for hybrid fields.

    [Explore hybrid fields](tutorials/anisotropy.md)

- **Look at polaritons**

    Resolve coupled surface modes in a thin film or lower and upper branches in a material-filled cavity.

    [Calculate cavity polaritons](tutorials/cavity-polaritons.md)

- **Design a multilayer**

    Connect physical derivatives to shared or independent thickness controls, then pass the objective to an external optimiser.

    [Compare design spaces](tutorials/layer-design.md)

</div>

## Further into the physics

The same tools cover [rotated hyperbolic polaritons](tutorials/rotated-hyperbolic.md), [branches through zero group velocity](tutorials/stopped-light.md), and [outgoing QNMs with residue normalisation](tutorials/qnm-normalisation.md). For the numerical picture behind the APIs, read [full anisotropy and the four kernels](guides/full-anisotropy.md) and [derivatives into observables](guides/derivatives.md).

## Choose your starting point

For modal analysis, the [Python quickstart](getting-started/python.md) gets from an installed package to a guided mode in a few lines. For reflection and transmission, start with the [Rust thin-film example](getting-started/rust.md). The [tutorials](tutorials/index.md) build on those first calculations; the [concept guides](guides/modes.md) explain the mathematics and conventions.

The examples use core 0.2.2, mode/Python 0.3.0, design 0.1.0, materials 0.2.0 and units 0.1.1. [Package pages](packages/mode.md) explain where each part fits, and the [API reference](api.md) gives the current interfaces.
