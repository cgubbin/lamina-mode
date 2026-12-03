# Conventions

The examples use ordinary SI inputs in Python and explicit typed quantities in Rust. The main things to keep straight are the layer coordinate, the spectral variable and the meaning of a material argument.

## Coordinates and units

The layer normal is z, propagation is along x, and y is invariant. Finite layers run from left to right, with the first interface at z = 0. Python wavelengths and positions are in metres, beta is in rad/m, and effective index is dimensionless:

$$
k_0=\frac{2\pi}{\lambda_0},\qquad n_{\rm eff}=\frac{\beta}{k_0}.
$$

Rust coordinate and quantity types specify their units. The canonical angular wavenumber used by the planar numerical interfaces is in inverse centimetres. Cyclic wavenumber $1/\lambda$ and angular wavenumber $2\pi/\lambda$ differ by $2\pi$; a unit conversion does not remove that distinction.

## Materials and orientation

A scalar material argument is relative permittivity. For a nonmagnetic medium, `Layer.from_index(n, thickness_m)` is the convenience constructor that turns an index into epsilon. The tensor constructors likewise take constitutive responses, not lists of refractive indices.

A rotation maps the material axes into the stack frame. `optic_axis=(theta, phi)` measures theta from z and phi from x towards y, in radians. See the [anisotropy tutorial](tutorials/anisotropy.md) for a complete example.

## Phasors, attenuation and fields

Phasors use $\exp(i\beta x-i\omega t)$. At real frequency, positive imaginary beta gives attenuation in x. The intensity propagation length is

$$
L_I=\frac{1}{2\operatorname{Im}\beta};
$$

the amplitude decay length is twice this value.

Python field arrays give E in V/m and H in A/m. Low-level Rust relative-field types can use impedance-scaled magnetic components; check the selected type when comparing the two interfaces. Mode plots often divide by a maximum magnitude to show shape, while the returned field retains its own normalisation and phase convention.

At an interface, `side="+z"` and `side="-z"` select one-sided samples. Tangential E/H and normal D/B are the continuous quantities in the absence of surface sources. Normal E/H need not be continuous.

## What a result means

A counted search covers the stated spectral window and boundary conditions. An open structure also has a radiation continuum; the retained discrete count is not a complete field-space claim. Artificial walls and PMLs need separate convergence checks.

A numerical failure and an infeasible design are different outcomes. The APIs retain failure or derivative-availability information so the caller can decide what to do. In a tracking plot, a gap means an identity has no accepted value at that station; the associated record explains why.

For the mathematical details, read [the modal problem](guides/modes.md) and [tracking and characterisation](guides/tracking.md).
