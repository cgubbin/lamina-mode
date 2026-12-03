# Coupled surface phonon polaritons in a finite film

Two nearby interfaces interact through their evanescent fields. A symmetric polar-dielectric film therefore has two TM surface-polariton branches with opposite magnetic-field parity. Making the film thicker separates the surfaces and brings both branches towards the single-interface dispersion.

![Film polariton branches and fields](../assets/film-polaritons.png)

This calculation is air / SiC / air at 11.3 micrometres, sweeping film thickness from 50 nm to 5 micrometres. The Lorentz parameters are epsilon-infinity 6.7, TO frequency 23.79 THz and LO frequency 29.07 THz. Damping is set to zero to expose the branch structure and permit a direct real parity-equation reference. The [single-interface example](sic.md) separately demonstrates nonzero damping.

Download [film_polaritons.py](../examples/film_polaritons.py) and run:

```sh
python film_polaritons.py --output-dir results
```

Use the Python/NumPy/Matplotlib installation from the [Python quickstart](../getting-started/python.md) and [slab tutorial](slab.md).

## Branches, fields and physical interpretation

For this symmetric structure Hy is even or odd about the film centre. The two fields in the 200 nm film panel are separately phase aligned and normalised for display. Their opposite parity identifies the branches beyond simply ordering two roots.

The material has negative permittivity at this wavelength. Use `modal_basis` on an explicit complex chart with proper exterior sheets. Positive-definite lossless guided enumeration is not the appropriate interface for this film.

For independent reference, define `a = sqrt(beta^2-k0^2)` in air and `b = sqrt(beta^2-epsilon*k0^2)` in the film, both positive for these real bound roots. The TM interface conditions give:

```text
even Hy: tanh(b*d/2) + epsilon*a/b = 0
odd  Hy: coth(b*d/2) + epsilon*a/b = 0
```

The script brackets these scalar reference equations, then asks Lamina to discover/refine the corresponding roots in small separate chart windows. Analytic roots place the windows; the plotted numerical roots are returned by Lamina. This targeted two-branch check is not a global spectral-completeness claim.

Every root must agree with its parity reference within 1e-8 relative error. Reconstructed fields must satisfy the expected parity within 1e-6. At 5 micrometres both branches approach the independent single-interface beta within 0.2%; the observed discrepancy is about 0.0113%.

This demonstrates finite-film coupling, branch splitting and field reconstruction in the specified classical local material model. It does not include nonlocality, roughness, growth errors or an optimisation for fabrication tolerance. [Calculation data](../assets/film-polaritons.json).
