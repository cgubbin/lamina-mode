"""Complex-window coupled discovery and independently fallible field recovery."""
import numpy as np
import pytest
import lamina


def fixture():
    a = 0.5
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    epsilon = r @ np.diag([4.5, 5., 5.]) @ r.T + .001j * np.eye(3)
    stack = lamina.Stack(2., [lamina.Layer(lamina.TensorMaterial(epsilon), .3e-6)], 2.)
    k0 = 2*np.pi/1.5e-6
    window, _ = lamina.chart_window_covering(
        stack, 1.5e-6, ((np.sqrt(2)*k0*1.001, np.sqrt(5)*k0), (-.03*k0, .03*k0)),
        ('proper', 'proper'))
    return stack, window


def test_coupled_window_preserves_two_roots_and_backend_provenance():
    stack, window = fixture()
    basis = lamina.modal_basis(stack, 1.5e-6, 'all', window)
    assert basis.status == 'complete'
    assert basis.expected == basis.found == 2
    for mode in basis.modes:
        assert 'transfer4' in mode.source_backend.lower()
    e, h = basis.field_arrays(np.linspace(-.2e-6, .5e-6, 11))
    assert e.shape == h.shape == (2, 11, 3)
    assert np.isfinite(e).all() and np.isfinite(h).all()


def test_postprocessing_failure_retains_roots_and_explicit_field_override():
    stack, window = fixture()
    with pytest.raises(lamina.FieldsFailed) as caught:
        lamina.modal_basis(stack, 1.5e-6, 'all', window, field_characteristic_limit=0.)
    partial = caught.value.partial_basis
    assert isinstance(partial, lamina.PartialModalBasis)
    assert partial.expected == partial.found == 2
    assert partial.evidence['discovery_complete']
    assert not partial.evidence['normalisation_available']
    roots = partial.beta_rad_per_m
    z = np.linspace(0, .3e-6, 7)
    with pytest.raises(lamina.FieldsFailed):
        partial.field_arrays(z)
    e, h = partial.field_arrays(z, characteristic_limit=1e-7)
    a = .7 + .4j
    ea, ha = partial.field_arrays(z, amplitude=a, characteristic_limit=1e-7)
    np.testing.assert_allclose(ea, a*e, rtol=1e-12, atol=1e-12*np.max(abs(e)))
    np.testing.assert_allclose(ha, a*h, rtol=1e-12, atol=1e-12*np.max(abs(h)))
    assert partial.beta_rad_per_m == roots
    assert not e.flags.writeable and not h.flags.writeable


def test_bilinear_basis_scale_with_independent_simpson_and_exterior_tails():
    stack, window = fixture()
    basis = lamina.modal_basis(stack, 1.5e-6, 'all', window)
    k0 = 2*np.pi/1.5e-6
    for index, mode in enumerate(basis.modes):
        estimates = []
        for panels in (128, 256):
            z = np.linspace(0., .3e-6, panels+1)
            e, h = basis.field_arrays(z, modes=[index])
            # The final Simpson endpoint must approach from inside the film.
            ei, hi = basis.field_arrays([.3e-6], modes=[index], side='-z')
            e = e[0].copy(); h = h[0].copy()
            e[-1] = ei[0, 0]; h[-1] = hi[0, 0]
            density = .5*(e[:, 1]*h[:, 2]-e[:, 2]*h[:, 1])
            weights = np.ones(panels+1); weights[1:-1:2] = 4; weights[2:-1:2] = 2
            value = .3e-6/(3*panels)*np.dot(weights, density)
            q = k0*np.sqrt(complex(2.-mode.n_eff**2))
            if q.imag < 0: q = -q
            for depth, side in [(0., '-z'), (.3e-6, '+z')]:
                et, ht = basis.field_arrays([depth], modes=[index], side=side)
                flux = .5*(et[0,0,1]*ht[0,0,2]-et[0,0,2]*ht[0,0,1])
                value += 1j*flux/(2*q)
            estimates.append(value)
        assert abs(estimates[1]-estimates[0]) < 1e-7
        assert abs(estimates[1]-1.) < 1e-6


def test_near_degenerate_isotropic_pair_retains_both_roots_and_group():
    exterior = 1.444**2
    stack = lamina.Stack(exterior, [(exterior+.01, .6e-6)], exterior)
    # A local exterior chart excluding beta=0; no broad rectangle approximation.
    window = lamina.ChartWindow((-8., -1.), (-.1, .1))
    basis = lamina.modal_basis(stack, 1.55e-6, 'all', window)
    assert basis.status == 'complete'
    assert basis.expected == basis.found == 2
    assert tuple(tuple(g) for g in basis.groups) == ((0, 1),)
    values = [m.n_eff for m in basis.modes]
    assert 0 < abs(values[0]-values[1]) < 1e-6
    # Distinct accepted poles survive grouping; no single modal identity asserted.
    assert len(set(basis.beta_rad_per_m)) == 2
    e, h = basis.field_arrays(np.linspace(0., .6e-6, 11))
    assert np.isfinite(e).all() and np.isfinite(h).all()


@pytest.mark.parametrize('epsilon, reason', [
    (np.array([[4.5+.001j,.02,0],[0,5+.001j,0],[0,0,5+.001j]]), 'nonreciprocal'),
    (np.diag([4.5-.001j,5-.001j,5-.001j]), 'passive'),
    (np.diag([-4.5+.001j,5+.001j,5+.001j]), 'positive-real-part'),
])
def test_unqualified_constitutive_classes_fail_explicitly(epsilon, reason):
    stack = lamina.Stack(2., [lamina.Layer(lamina.TensorMaterial(epsilon), .3e-6)], 2.)
    with pytest.raises(lamina.InvalidInput, match=reason):
        lamina.modal_basis(stack, 1.5e-6, 'all', lamina.ChartWindow((-3.,.5),(-.2,.2)))


def test_general_tensor_rotation_matches_independent_complex_poles():
    a, b = .5, .35
    rz = np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
    ry = np.array([[np.cos(b),0,np.sin(b)],[0,1.,0],[-np.sin(b),0,np.cos(b)]])
    r = rz@ry
    epsilon = r@np.diag([4.4,5.,4.8])@r.T+.001j*np.eye(3)
    stack = lamina.Stack(1.444**2,[lamina.Layer(lamina.TensorMaterial(epsilon),.3e-6)],1.444**2)
    k0=2*np.pi/1.55e-6
    window,_=lamina.chart_window_covering(stack,1.55e-6,((1.444*k0*1.0001,np.sqrt(5)*k0),(-.05*k0,.05*k0)),('proper','proper'))
    basis=lamina.modal_basis(stack,1.55e-6,'all',window)
    assert basis.status=='complete' and basis.found==2
    # Independent 65-digit unsplit Maxwell matching, not a second Lamina backend.
    expected=[1.8343800485649688+.0001852544988020682j,1.6301958236162648+.00009016147516597344j]
    np.testing.assert_allclose([m.n_eff for m in basis.modes],expected,rtol=1e-8,atol=0)


def test_boundary_pole_reports_unresolved_coverage():
    stack, window = fixture()
    full = lamina.modal_basis(stack, 1.5e-6, 'all', window)
    coordinate = .5*np.log(full.modes[0].n_eff**2-2.)
    # Put the independently qualified pole on the right edge. A boundary pole
    # invalidates this winding domain rather than proving an empty spectrum.
    boundary = lamina.ChartWindow((-2.8016994604858483, coordinate.real),
                                 (-.8083647645890257, .8083647645890257))
    result = lamina.modal_basis(stack, 1.5e-6, 'all', boundary)
    assert result.status != 'complete'
    assert result.unresolved


def test_lossy_exterior_is_explicitly_outside_coupled_envelope():
    lossy = lamina.Tabulated((.7e-6,3e-6),(2.+.001j,2.+.001j))
    stack = lamina.Stack(lossy,[(4.8,.3e-6)],2.)
    with pytest.raises(lamina.InvalidInput, match='lossless isotropic exteriors'):
        lamina.modal_basis(stack,1.5e-6,'all',lamina.ChartWindow((-3.,.5),(-.2,.2)))
