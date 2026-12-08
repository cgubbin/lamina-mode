"""Continuous SOI fields without removing the substrate (lamina-py >= 0.4)."""
import json
import numpy as np
import lamina

wavelength = 1.55e-6
silicon, silica = lamina.Material(3.476**2), lamina.Material(1.444**2)
core = lamina.Layer(silicon, 220e-9)
reference = lamina.enumerate_guided_modes(
    lamina.Stack(silica, [core], silica),
    lamina.GuidedRequest(wavelength_m=wavelength, family="TE"),
)
beta_seed = float(reference.beta_rad_per_m[0].real)
stack = lamina.Stack(silicon, [lamina.Layer(silica, 1.49e-6), core], silica)
window, _ = lamina.chart_window_covering(
    stack, wavelength,
    ((.995*beta_seed,1.005*beta_seed), (1e-6,5e3)),
    ("improper","proper"),
)
basis = lamina.modal_basis(
    stack, wavelength, "TE", window, finite_distance_fields=True,
)
profile = basis.profile(0, np.linspace(-.5e-6,2.21e-6,501))
assert np.isfinite(profile.electric_v_per_m).all()
assert np.isfinite(profile.magnetic_a_per_m).all()
assert profile.field_qualification["leakage_accuracy"] == "not_established"
print("beta (rad/m):", profile.beta_rad_per_m)
print("E and H array shapes:", profile.electric_v_per_m.shape, profile.magnetic_a_per_m.shape)
print(json.dumps(profile.field_qualification, indent=2))
