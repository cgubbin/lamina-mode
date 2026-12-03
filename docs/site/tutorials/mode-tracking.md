# Track and characterise modes

Here we put two planar dielectric guides close enough for their evanescent fields to interact. We keep the first guide fixed and change the thickness of the second. The interesting part is not just the pair of effective indices: one branch moves its field from the first guide into the second as the geometry passes through the symmetric case.

This is a one-dimensional layered structure. It demonstrates interacting planar guides, not the cross-section of a two-dimensional integrated directional coupler.

![Tracked modes, power localisation, group index and fields](../assets/mode-tracking.png)

[Open the full-size figure](../assets/mode-tracking.png).

## 1. Define the family of structures

At 1550 nm, both guides have refractive index 2.2 and sit in air. The first is 350 nm thick. A 250 nm air gap separates it from the second, whose thickness runs from 220 to 480 nm.

```python
import lamina
import numpy as np


def stack(d):
    return lamina.Stack(
        left=1.0,
        layers=[
            lamina.Layer.from_index(2.2, 350e-9),
            lamina.Layer.from_index(1.0, 250e-9),
            lamina.Layer.from_index(2.2, float(d)),
        ],
        right=1.0,
    )


d = np.linspace(220e-9, 480e-9, 21)
request = lamina.GuidedRequest(wavelength_m=1.55e-6, family="TE")
```

The first interface remains at z = 0. The second guide starts at z = 600 nm throughout, so the change is the thickness of finite layer 2, not a translation of the whole structure.

## 2. Track fields, not just sorted numbers

```python
sweep = lamina.track_guided_modes(
    [stack(thickness) for thickness in d],
    request,
    parameter=lamina.Parameter.thickness(2),
    values=d,
)

for identity in sweep.modes:
    print(identity.born, identity.lost_at, identity.cause)
```

Every station has a counted basis. Matching uses power overlap between neighbouring structures; the supplied thickness parameter and values add a local beta prediction to help break ties. Two branches are followed over the whole sweep. A third enters the guided set at station 16 on this grid, where the second guide is 428 nm thick. That is a sampled onset, not an exact cutoff thickness.

`identity.indices[k]` gives the matching mode index in station k's basis. Use that map when requesting fields or observables. The [tracking guide](../guides/tracking.md) explains births, ambiguity and the difference between a certified cutoff and incomplete coverage.

## 3. Find out where the power goes

```python
k = 10
basis = sweep.bases[k]
i = sweep.modes[0].indices[k]
fractions = basis.power_fractions(i)
print(fractions)
```

Fractions are ordered left exterior, finite layers, right exterior. At the symmetric 350 nm station, the highest-index mode gives approximately

```text
[0.03940709, 0.39210761, 0.13697061, 0.39210761, 0.03940709]
```

The two guides carry equal power there. On either side of that geometry the balance changes, even though the branch remains continuous. This is why following a branch and following “the field mainly in guide one” are different questions.

Use `basis.field_arrays(z_m, modes=[i])` to see the same change directly. The field panel compares three stations, each rescaled for display. The shaded region is the fixed first guide; the second guide begins at 600 nm and its right boundary moves.

## 4. Calculate group index and physical sensitivities

```python
group = basis.group_index(i)
print(group.value, group.energy_estimate, group.relative_discrepancy)

z = np.linspace(-0.8e-6, 1.75e-6, 501)
sensitivity = basis.sensitivity(
    i, lamina.Parameter.thickness(2), z, frame="fixed_lab"
)
print(sensitivity.dbeta_rad_per_m)
print(sensitivity.power_fraction_rates)
```

At the symmetric station, the highest-index mode has group index about 2.15258032. `group_index` checks its spectral derivative against the energy-velocity estimate. A group index is not the same as the effective index; the difference is waveguide dispersion even with constant material indices.

The sensitivity contains the rate of beta, the normalised field rates, regional power rates and conditioning/sample evidence. Thickness rates are per metre. Multiply by $10^{-9}$ to express a rate per nanometre.

For fixed-lab field rates, compare samples at fixed physical positions away from a moving interface. A material-attached observation answers a different question. Always inspect `sample_failures`; a failed sample is not a zero physical derivative. The power fractions sum to one and their rates sum to zero.

## 5. Run the complete calculation

Download [mode_tracking.py](../examples/mode_tracking.py). With the [Python package installed](../getting-started/python.md), add plotting dependencies and run:

```sh
python -m pip install numpy==2.4.4 matplotlib==3.10.5
python mode_tracking.py --output-dir results
```

The script writes the figure and [calculation data](../assets/mode-tracking.json). It checks counted coverage, retained identities and the additional mode's birth; verifies the exchange of localisation; and compares effective-index, power-fraction and fixed-lab electric-field rates against independently solved neighbouring structures. The three relative derivative discrepancies are about $5$–$6\times10^{-8}$ in this run. A separate finite difference checks the group index.

Next, try [hybrid spectral continuation](hybrid-continuation.md), where the control is wavelength and the mode family cannot be separated into TE and TM.
