# Guided slab fields and sensitivities

The geometry is air / 300 nm dielectric (index 2) / air, at 1550 nm vacuum wavelength. The finite layer occupies `0 <= z <= 300e-9`; propagation is parallel to the interfaces.

Install plotting tools, download the complete [slab.py](../examples/slab.py) source, and run:

```sh
python -m pip install lamina-py==0.3.0 numpy==2.4.4 matplotlib==3.10.5
python slab.py --output-dir results
```

The script writes `slab.png` and `slab.json`. It checks the effective index against the symmetric-slab TE dispersion relation and checks the thickness derivative using centred finite differences at several step sizes.

![Slab calculation](../assets/slab.png)

For fields, `basis.field_arrays(z_m)` returns complex arrays shaped `(number_of_modes, number_of_positions, 3)` for E and H. The components are Cartesian and the positions are in metres. Field scales are V/m and A/m under the basis normalisation. The displayed electric field is divided by its maximum magnitude so its shape is easy to see.

The plotted sensitivity varies the physical layer thickness at fixed wavelength and material response. It is not a total derivative along a dispersive frequency trajectory.
