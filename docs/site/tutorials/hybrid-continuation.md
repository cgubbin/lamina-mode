# Follow hybrid dispersion branches

A geometry sweep and a spectral sweep are not the same tracking problem. In this example the structure stays fixed while the wavelength changes. Its rotated tensor couples TE and TM, so the modes are hybrid. We compare a counted wavelength sweep with continuation of one seeded branch.

![Hybrid counted sweep and single-mode continuation](../assets/hybrid-continuation.png)

[Open the full-size figure](../assets/hybrid-continuation.png).

## The structure

The slab is 500 nm thick, in air, with ordinary index 1.8 and extraordinary index 2.3. Its optic axis has polar angle $\theta=60^\circ$ and azimuth $\phi=0.4$ radians.

```python
import math
import lamina
import numpy as np

material = lamina.Uniaxial(
    ordinary=1.8**2,
    extraordinary=2.3**2,
    optic_axis=(math.pi/3, 0.4),
)
stack = lamina.Stack(1.0, [lamina.Layer(material, 500e-9)], 1.0)
wavelengths = np.linspace(1.55e-6, 1.6e-6, 6)
request = lamina.GuidedRequest(wavelength_m=1.55e-6, family="all")
```

## Count the bases and retain identity

```python
sweep = lamina.sweep_wavelength(stack, request, wavelengths)
for basis in sweep.bases:
    print(basis.expected, basis.found, basis.completeness)
```

All six stations have complete three-mode bases in this calculation. For hybrid modes, the sweep uses branch continuation to connect the modes between those counted stations. The row of `sweep.n_eff` refers to an identity, not simply to a fresh sort at each wavelength.

## Follow just one seeded mode

```python
seed = sweep.bases[0]
continuation = seed.continue_mode(
    mode_index=0,
    wavelengths_m=wavelengths[1:],
    radius=100.0,
)
print(continuation.stop_kind, continuation.stop_cause)
```

The new wavelengths must move monotonically away from the seed, so the seed wavelength is omitted from `wavelengths_m`. The radius is a cap in the solver's native chart units, not a wavelength interval or an effective-index tolerance; neighbouring counted roots can impose a tighter radius.

For this example `stop_kind` is `None`, and the continued values agree with the corresponding branch of the counted sweep within $10^{-8}$ in effective index. Inspect `radii` and `shrinks` as well as the values. A crowded branch, uncertain predictor, nearby singularity or exterior-sheet problem can stop a continuation. A stop is useful information, not an instruction to relabel a neighbouring root.

## What is being established?

The single-mode continuation establishes a local identity along the reached path. The counted sweep additionally accounts for the guided modes at each requested station. Neither statement establishes the complete field space of an open structure, which also has a radiation continuum.

This route uses analytic materials and isotropic open exteriors. `track_guided_modes` for a sequence of geometries currently accepts TE/TM bases, so it is not substituted for this hybrid spectral workflow.

Download [hybrid_continuation.py](../examples/hybrid_continuation.py) and run:

```sh
python hybrid_continuation.py --output-dir results
```

Use the same published package and plotting environment as the [guided-field tutorial](slab.md). The [recorded data](../assets/hybrid-continuation.json) include the counts, continuation radii, shrink events and stop record.
