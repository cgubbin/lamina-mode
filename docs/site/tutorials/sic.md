# A surface phonon polariton at an air–SiC interface

A semi-infinite polar dielectric can support a TM surface wave where its relative permittivity is negative. This example uses a single-oscillator Lorentz response with high-frequency permittivity 6.7, transverse and longitudinal frequencies 23.79 and 29.07 THz, and damping 0.1428 THz. Frequency parameters are converted to vacuum angular wavenumber before constructing `lamina.Lorentz`.

Download [sic.py](../examples/sic.py) and run:

```sh
python -m pip install lamina-py==0.3.0 numpy==2.4.4 matplotlib==3.10.5
python sic.py --output-dir results
```

![Surface-wave dispersion and field](../assets/sic.png)

The complex-mode search uses `chart_window_covering` and `modal_basis`, with proper exterior sheets. Its finite search rectangle is placed around the analytic estimate `beta = k0 * sqrt(epsilon / (epsilon + 1))`. This is a targeted surface-wave calculation, not a blind enumeration of every mode.

The script checks that propagation constants agree with this independent interface formula and that the unsquared TM interface condition is satisfied. Agreement uses the same evaluated permittivity and therefore validates the electromagnetic calculation, not the accuracy of the material model against experiment.

Positive imaginary beta gives attenuation along propagation. The intensity propagation length is `1 / (2 * Im(beta))`; the amplitude decay length is twice as large. The field plot shows a relative electric-field magnitude at 11.3 micrometres. It uses positions on both sides of the interface, excluding the discontinuity itself.

This example is a single semi-infinite interface. It does not model a fabricated finite film or establish fabrication robustness.
