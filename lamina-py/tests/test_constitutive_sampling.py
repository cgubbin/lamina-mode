"""Public value sampling bridge reuses native constitutive models and rotations."""
import math
import numpy as np
import pytest
import lamina

def test_scalar_tensor_order_units_and_immutable_snapshots():
    stack=lamina.Stack(1.,[(4.,220e-9)],lamina.Material(2.25,1.2))
    epsilon,mu,isotropic=stack.constitutive_tensors(1.55e-6)
    assert epsilon.shape==mu.shape==(3,3,3)
    assert epsilon.dtype==mu.dtype==np.complex128
    np.testing.assert_array_equal(epsilon[:,0,0],[1.,4.,2.25])
    np.testing.assert_array_equal(mu[:,0,0],[1.,1.,1.2])
    np.testing.assert_array_equal(isotropic,[True,True,True])
    for value in epsilon,mu,isotropic:
        assert not value.flags.writeable
        with pytest.raises(ValueError):value.setflags(write=True)
    np.testing.assert_array_equal(stack.interfaces_m,[0.,220e-9])

def test_full_tensor_rotations_and_structural_class_are_preserved():
    rotation=lamina.Rotation.from_optic_axis(.43,.71)
    tensor=np.array([[3.,.2,.1],[.2,4.,.15],[.1,.15,5.]])
    magnetic=np.array([[1.1,.01,.02],[.01,.9,.03],[.02,.03,1.2]])
    material=lamina.TensorMaterial(tensor,magnetic,rotation)
    stack=lamina.Stack(1.,[(material,270e-9)],2.25)
    epsilon,mu,isotropic=stack.constitutive_tensors(1.55e-6)
    r=rotation.as_array()
    np.testing.assert_allclose(epsilon[1],r@tensor@r.T,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(mu[1],r@magnetic@r.T,rtol=1e-14,atol=1e-14)
    np.testing.assert_array_equal(isotropic,[True,False,True])
    # Equal tensor entries do not silently become a structurally scalar region.
    eps,_,flags=lamina.Stack(1.,[(lamina.TensorMaterial(np.eye(3)*4),270e-9)],1.).constitutive_tensors(1.55e-6)
    assert not flags[1]
    np.testing.assert_array_equal(eps[1],np.eye(3)*4)

def test_dispersion_is_sampled_at_the_requested_physical_wavelength():
    material=lamina.SellmeierMaterial(1.,((1.2,.2e-6),))
    stack=lamina.Stack(1.,[(material,220e-9)],1.)
    for wavelength in [1e-6,1.55e-6]:
        epsilon,_,_=stack.constitutive_tensors(wavelength)
        expected=1.+1.2*wavelength**2/(wavelength**2-(.2e-6)**2)
        np.testing.assert_allclose(epsilon[1],np.eye(3)*expected,rtol=1e-14)

@pytest.mark.parametrize('material',[
    lamina.Lorentz(2.2,((.3,8e6,2e5),)),
    lamina.DrudeLorentz(3.,2e6,1e5,((.2,8e6,2e5),)),
    lamina.Tabulated((1e-6,2e-6),(2.4+.1j,3.+.2j)),
])
def test_existing_complex_dispersive_models_use_native_units(material):
    epsilon,mu,flags=lamina.Stack(1.,[(material,220e-9)],1.).constitutive_tensors(1.55e-6)
    np.testing.assert_allclose(epsilon[1],np.eye(3)*material.relative_permittivity_at(1.55e-6),rtol=1e-13,atol=1e-14)
    np.testing.assert_array_equal(mu[1],np.eye(3))
    assert flags[1]

def test_tabulated_snapshot_does_not_silently_extrapolate():
    material=lamina.Tabulated((1e-6,2e-6),(2.4+.1j,3.+.2j))
    with pytest.raises(lamina.InvalidInput):
        lamina.Stack(1.,[(material,220e-9)],1.).constitutive_tensors(.9e-6)

@pytest.mark.parametrize('wavelength',[0.,-1.,float('nan'),float('inf')])
def test_invalid_wavelength_is_not_a_value_snapshot(wavelength):
    with pytest.raises(lamina.InvalidInput):
        lamina.Stack(1.,[],1.).constitutive_tensors(wavelength)
