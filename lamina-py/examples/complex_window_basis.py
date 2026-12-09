"""Complex propagation constants and vector fields of passive dielectric films.

Run with a release supporting coupled family='all'. Lengths are metres and
beta is rad/m. Each explicit window counts discrete poles on its chosen sheet;
this is not a complete representation of the radiation continuum.
"""
import numpy as np
import lamina

wavelength = 1.5e-6
k0 = 2*np.pi/wavelength
exterior = 2.

# Separable lossy film: request its TE family through the complex-window API.
material = lamina.Tabulated((.7e-6, 3e-6), (4.8+.001j, 4.8+.001j))
scalar = lamina.Stack(exterior, [lamina.Layer(material, .3e-6)], exterior)

# Coupled film: rotation mixes tangential electric polarisations.
angle = .5
rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                     [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
epsilon = rotation@np.diag([4.5, 5., 5.])@rotation.T + .001j*np.eye(3)
coupled = lamina.Stack(exterior, [lamina.Layer(lamina.TensorMaterial(epsilon), .3e-6)], exterior)

for stack, family in [(scalar, 'TE'), (coupled, 'all')]:
    window, _ = lamina.chart_window_covering(
        stack, wavelength,
        ((np.sqrt(exterior)*k0*1.001, np.sqrt(5.)*k0), (-.03*k0, .03*k0)),
        ('proper', 'proper'))
    basis = lamina.modal_basis(stack, wavelength, family, window)
    print(f'{family}: {basis.status}; counted={basis.expected}, found={basis.found}')
    if not basis.is_complete:
        raise RuntimeError(f'unresolved spectral coverage: {basis.unresolved}')
    for index, mode in enumerate(basis.modes):
        print(f'  mode {index}: n_eff={mode.n_eff}, beta={mode.beta_rad_per_m} rad/m')
    electric, magnetic = basis.field_arrays(np.linspace(-.2e-6, .5e-6, 21))
    print(f'  E[V/m], H[A/m] shapes: {electric.shape}, {magnetic.shape}')

# Modal-basis fields use the documented unconjugated bilinear scale. They do
# not acquire Hermitian unit-power or physical pole normalisation from this call.
