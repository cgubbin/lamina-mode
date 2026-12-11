"""Weak attenuation assessment against independent scalar references."""
import json
from dataclasses import replace
import numpy as np
import pytest
import lamina

WL=1.55e-6
ES,EB=12.115030377941348,2.097725277899366


def solve(t,imag):
    stack=lamina.Stack(ES,[(EB,t),(ES,.22e-6),(EB,1e-6)],1.)
    k0=2*np.pi/WL
    window,_=lamina.chart_window_covering(stack,WL,
        ((2.84*k0,2.86*k0),(imag[0]*k0,imag[1]*k0)),('improper','proper'))
    return lamina.modal_basis(stack,WL,'TE',window,finite_distance_fields=True)


@pytest.fixture(scope='module',params=[(.5e-6,(1e-7,1e-3),True),(1e-6,(1e-12,1e-6),True),
    (2e-6,(1e-20,1e-10),False),(2e-6,(1e-16,1e-6),False)])
def case(request):
    t,window,resolved=request.param
    b=solve(t,window)
    i=next(m.index for m in b.modes if m.direction=='forward')
    return b,i,resolved


def test_component_quality_preserves_count_and_raw_point(case):
    b,i,resolved=case
    before=b.to_json()
    q=b.beta_accuracy(i)
    assert b.is_complete and b.to_json()==before
    assert q.beta_rad_per_m==b.modes[i].beta_rad_per_m
    assert q.real.status=='estimated_resolved'
    assert q.real.require_value()==b.modes[i].beta_rad_per_m.real
    assert q.imaginary.status==('estimated_resolved' if resolved else 'unresolved')
    if resolved:
        assert q.imaginary.require_value()==b.modes[i].beta_rad_per_m.imag
        reference = 1.8485082489423264e-5 if b.modes[i].n_eff.imag>1e-7 else 8.707444968441698e-10
        assert b.modes[i].n_eff.imag==pytest.approx(reference,rel=1e-6)
    else:
        with pytest.raises(lamina.AccuracyUnavailable):
            q.imaginary.require_value()
        # Independent 60/90-digit reference. The raw value is deliberately
        # retained even though the requested component accuracy is unavailable.
        assert b.modes[i].n_eff.imag>20*1.932e-18
    assert q.evidence.indicator_is_bound is False


def test_units_and_owned_record_round_trip(case):
    b,i,_=case
    q=b.beta_accuracy(i)
    e=q.evidence
    np.testing.assert_allclose(e.physical_newton_correction_rad_per_m,
        e.physical_characteristic/e.physical_beta_derivative_per_rad_per_m,rtol=1e-13,atol=0)
    np.testing.assert_allclose(e.mapped_roundoff_indicator_rad_per_m,
        e.native_residual_floor/abs(e.physical_beta_derivative_per_rad_per_m),rtol=1e-13,atol=0)
    indicator=max(abs(e.physical_newton_correction_rad_per_m),e.mapped_roundoff_indicator_rad_per_m)
    assert q.imaginary.absolute_error_indicator_rad_per_m==pytest.approx(indicator,rel=1e-13)
    text=q.to_json()
    assert json.loads(text)['schema_version']==1
    assert json.loads(b.to_json())['schema_version']==lamina.SCHEMA_VERSION
    again=lamina.BetaAccuracy.from_json(text)
    assert again==q and again.canonical_hash()==q.canonical_hash()


def test_looser_explicit_absolute_tolerance_can_pass_weak_component():
    b=solve(2e-6,(1e-20,1e-10));i=0
    q=b.beta_accuracy(i)
    assert q.imaginary.status=='unresolved'
    relaxed=b.beta_accuracy(i,relative_tolerance=0.,
        absolute_tolerance_rad_per_m=2*q.imaginary.absolute_error_indicator_rad_per_m)
    assert relaxed.imaginary.require_value()==b.modes[i].beta_rad_per_m.imag


@pytest.mark.parametrize('kwargs',[dict(relative_tolerance=-1.),dict(relative_tolerance=np.nan),
    dict(relative_tolerance=np.inf),dict(absolute_tolerance_rad_per_m=-1.),
    dict(absolute_tolerance_rad_per_m=np.inf)])
def test_invalid_controls_preserve_basis(kwargs):
    b=solve(1e-6,(1e-12,1e-6));before=b.to_json()
    with pytest.raises(lamina.InvalidInput):b.beta_accuracy(0,**kwargs)
    assert b.to_json()==before


def test_missing_native_floor_is_unavailable_instead_of_success():
    stack=lamina.Stack(1.,[(4.,.6e-6)],1.)
    b=lamina.enumerate_guided_modes(stack,lamina.GuidedRequest(wavelength_m=1e-6,family='TE'))
    with pytest.raises(lamina.AccuracyUnavailable,match='floor'):
        b.beta_accuracy(0)


def test_json_cannot_claim_a_bound_or_resolve_an_excessive_indicator():
    b=solve(2e-6,(1e-20,1e-10));q=b.beta_accuracy(0)
    data=q.to_dict();data['imaginary']['status']='estimated_resolved'
    with pytest.raises(lamina.SchemaError):lamina.BetaAccuracy.from_json(json.dumps(data))
    data=q.to_dict();data['evidence']['indicator_is_bound']=True
    with pytest.raises(lamina.SchemaError):lamina.BetaAccuracy.from_json(json.dumps(data))
    forged=replace(q.imaginary,status='estimated_resolved')
    with pytest.raises(lamina.AccuracyUnavailable):forged.require_value()


def test_coupled_assessment_dispatches_the_retained_transfer_search():
    eps=np.array([[4.3,.12,.08],[.12,4.8,.06],[.08,.06,4.5]],complex)+.001j*np.eye(3)
    stack=lamina.Stack(2.1,[(lamina.TensorMaterial(eps),.3e-6)],2.1)
    k0=2*np.pi/WL
    window,_=lamina.chart_window_covering(stack,WL,
        ((np.sqrt(2.1)*k0*(1+1e-4),2.3*k0),(-.05*k0,.05*k0)),('proper','proper'))
    basis=lamina.modal_basis(stack,WL,'all',window)
    assert basis.is_complete and basis.modes
    try:
        q=basis.beta_accuracy(0)
    except lamina.AccuracyUnavailable as error:
        # A missing native floor is legitimate unavailability. It must not
        # arise from dispatching Scatter4 against a retained Transfer4 gauge.
        assert 'round-off floor' in str(error)
    else:
        assert q.source_backend.endswith('::Transfer4')


def test_accuracy_record_rejects_inconsistent_numeric_evidence():
    b=solve(1e-6,(1e-12,1e-6));q=b.beta_accuracy(0)
    for path,value in [('native_residual_floor',-1.),('mapped_roundoff_indicator_rad_per_m',0.)]:
        data=q.to_dict();data['evidence'][path]=value
        with pytest.raises(lamina.SchemaError):lamina.BetaAccuracy.from_json(json.dumps(data))
    data=q.to_dict();data['imaginary']['requested_tolerance_rad_per_m']*=2
    with pytest.raises(lamina.SchemaError):lamina.BetaAccuracy.from_json(json.dumps(data))


def test_accuracy_mode_index_is_checked():
    b=solve(1e-6,(1e-12,1e-6))
    with pytest.raises(lamina.InvalidInput):b.beta_accuracy(999)
