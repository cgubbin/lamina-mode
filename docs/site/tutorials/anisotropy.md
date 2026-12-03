# Rotated anisotropy and hybrid modes

An optic axis away from a symmetry plane couples the TE and TM field subspaces. A mode then has nonzero Ex, Ey, Ez, Hx, Hy and Hz. Its polarisation cannot be described by selecting a scalar TE or TM solver.

This example uses a 500 nm uniaxial dielectric slab in air at 1550 nm. Ordinary and extraordinary refractive indices are 1.8 and 2.3. The optic axis is tilted 60 degrees from the normal and swept in azimuth from x towards y.

![Rotated uniaxial slab](../assets/anisotropy.png)

[Open the full-size figure](../assets/anisotropy.png).

Download [anisotropy.py](../examples/anisotropy.py) and run:

```sh
python -m pip install lamina-py==0.3.0 numpy==2.4.4 matplotlib==3.10.5
python anisotropy.py --output-dir results
```

The central construction is:

```python
material = lamina.Uniaxial(
    ordinary=1.8**2,
    extraordinary=2.3**2,
    optic_axis=(math.pi/3, phi),
)
stack = lamina.Stack(1.0, [lamina.Layer(material, 500e-9)], 1.0)
request = lamina.GuidedRequest(1.55e-6, family="all")
basis = lamina.enumerate_guided_modes(stack, request, strict=True)
```

These material arguments are relative permittivities, not indices. `optic_axis=(theta, phi)` uses radians, theta measured from z and phi from x towards y. The material tensor is rotated into the stack frame as `R epsilon R.T`.

At zero azimuth this geometry is separable: the returned effective indices are approximately 1.55459877, 1.53026782 and 1.00657131, with labels TE, TM and TM. At an interior azimuth the modes are labelled hybrid. The figure shows every electric and magnetic component for the highest-index mode at phi = 37.5 degrees.

The script checks the real guided spectrum, the separable labels, invariance under rotation when ordinary and extraordinary indices coincide, agreement of that isotropic control with the merged scalar TE/TM ladders, and one-sided tangential E/H and normal D/B interface conditions, and unit longitudinal power. The plotted field amplitudes are rescaled only for display; returned Python guided fields have unit-power normalisation.

The lines in the angle plot join descending-effective-index ranks at each sample. They are not claimed to be globally tracked identities across arbitrary crossings. Use field-overlap tracking when identity matters. See [the modal guide](../guides/modes.md).

This positive-definite, lossless dielectric example demonstrates coupled full-tensor guided modes. It does not establish that the same guided-enumeration route accepts a lossy or indefinite hyperbolic material. [Calculation data](../assets/anisotropy.json).
