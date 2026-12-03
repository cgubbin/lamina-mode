# Numerical support libraries

Lamina uses independently useful open-source numerical crates. These libraries expose mathematical tools rather than an electromagnetic solver.

## argloc

Locate complex zeros or poles using argument-principle counts and adaptive rectangular subdivision. The contour integral counts zeros minus poles, with multiplicity. A zero search requires a pole-free target domain; mixed zeros and poles can cancel in the signed count. Boundary singularities and uncertain numerical counts require explicit handling.

See the [argloc API](https://docs.rs/argloc/) and [usage examples](https://github.com/cgubbin/argloc#readme).

## quad-rs

Adaptive Gauss–Kronrod integration over real intervals and parameterised complex contours, including scalar and supported structured outputs. Error estimates describe the numerical quadrature, not the physical fidelity of an integrand.

See the [quad-rs API](https://docs.rs/quad-rs/) and [real/complex integration examples](https://github.com/cgubbin/quad-rs#readme).

## quadtree_core

Adaptive spatial subdivision supports numerical discovery. See the [quadtree_core API](https://docs.rs/quadtree_core/). This is infrastructure; no electromagnetic completeness claim follows from subdivision alone.

Support libraries have their own versions. Follow the dependency requirements of the Lamina package you use; compatible versions need not share a version number.
