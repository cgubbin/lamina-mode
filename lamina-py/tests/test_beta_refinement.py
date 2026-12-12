"""Explicit physical values versus independent high-precision scalar references."""
import json
import numpy as np
import pytest
import lamina
from test_beta_accuracy import solve

@pytest.fixture(scope="module", params=[
    (0.5e-6,(1e-7,1e-3),1.8485082489423264e-5),
    (1e-6,(1e-12,1e-6),8.707444968441698e-10),
    (2e-6,(1e-20,1e-10),1.932032514749117e-18),
    (2e-6,(1e-16,1e-6),1.932032514749117e-18)])
def case(request):
    t,window,reference=request.param
    b=solve(t,window)
    i=next(m.index for m in b.modes if m.direction=="forward")
    return b,i,reference

def test_actual_finished_value_and_immutable_source(case):
    b,i,reference=case
    before=b.to_json()
    finished=b.refine_beta(i)
    assert finished.n_eff.imag==pytest.approx(reference,rel=1e-6)
    assert finished.original_beta_rad_per_m==b.modes[i].beta_rad_per_m
    assert finished.imaginary.require_value()==finished.beta_rad_per_m.imag
    assert b.to_json()==before
    assert finished.indicator_is_bound is False
    assert finished.characteristic=="core.scalar_state_ratio"
    assert len(finished.runs)==2
    assert finished.runs[0].matching_z_m!=finished.runs[1].matching_z_m

def test_separate_owned_record_and_existing_record_compatibility(case):
    b,i,_=case
    before=b.to_json(); raw_quality=b.beta_accuracy(i).to_json()
    f=b.refine_beta(i)
    text=f.to_json()
    assert json.loads(text)["schema_version"]==1
    assert json.loads(before)["schema_version"]==2
    again=lamina.BetaRefinement.from_json(text)
    assert again==f and again.canonical_hash()==f.canonical_hash()
    assert b.to_json()==before and b.beta_accuracy(i).to_json()==raw_quality
    loaded=lamina.ModalBasis.from_json(before)
    assert loaded.refine_beta(i).n_eff==f.n_eff
    for r in f.runs:
        assert r.beta_rad_per_m==pytest.approx(f.beta_rad_per_m,rel=1e-12)
        assert r.last_correction_rad_per_m==pytest.approx(r.residual_per_m/r.beta_derivative,rel=1e-10)

@pytest.fixture(scope="module")
def weak():return solve(2e-6,(1e-20,1e-10))

@pytest.mark.parametrize("z",[2.02e-6,2.08e-6,2.15e-6])
def test_explicit_matching_location(weak,z):
    f=weak.refine_beta(0,matching_z_m=z)
    assert f.runs[0].matching_z_m==pytest.approx(z,rel=1e-14)
    assert f.n_eff.imag==pytest.approx(1.932032514749117e-18,rel=1e-6)

@pytest.mark.parametrize("controls",[dict(relative_tolerance=-1.),dict(relative_tolerance=np.nan),
    dict(absolute_tolerance_rad_per_m=np.inf),dict(max_updates=0),dict(max_updates=257)])
def test_invalid_controls(weak,controls):
    before=weak.to_json()
    with pytest.raises(lamina.InvalidInput):weak.refine_beta(0,**controls)
    assert weak.to_json()==before

def test_failed_finishing_keeps_native_point(weak):
    before=weak.to_json()
    with pytest.raises(lamina.RefinementFailed):weak.refine_beta(0,matching_z_m=-1e-6)
    with pytest.raises(lamina.RefinementFailed):weak.refine_beta(0,relative_tolerance=1e-20)
    assert weak.to_json()==before

@pytest.mark.parametrize("field",["indicator_is_bound","beta_rad_per_m","imaginary","runs"])
def test_inconsistent_records_are_rejected(weak,field):
    d=weak.refine_beta(0).to_dict()
    if field=="indicator_is_bound":d[field]=True
    elif field=="beta_rad_per_m":d[field][1]*=2
    elif field=="imaginary":d[field]["absolute_error_indicator_rad_per_m"]*=2
    else:d[field][0]["beta_derivative"]=[0.,0.]
    with pytest.raises(lamina.SchemaError):lamina.BetaRefinement.from_json(json.dumps(d))


def test_tm_value_matches_an_independent_high_precision_reference():
    wavelength=1.55e-6; k=2*np.pi/wavelength
    stack=lamina.Stack(12.115030377941348,[(2.097725277899366,2e-6),
        (12.115030377941348,.22e-6),(2.097725277899366,1e-6)],1.)
    window,_=lamina.chart_window_covering(stack,wavelength,
        ((2.055*k,2.065*k),(1e-16*k,1e-8*k)),("improper","proper"))
    basis=lamina.modal_basis(stack,wavelength,"TM",window,finite_distance_fields=True)
    f=basis.refine_beta(0)
    assert f.polarisation=="TM" and not f.real_axis_enforced
    # Independent 80-digit transfer-state calculation with H'/epsilon continuity.
    assert f.n_eff.real==pytest.approx(2.0606441806105816,abs=1e-12)
    assert f.n_eff.imag==pytest.approx(1.2274326360274803e-11,rel=1e-6)

@pytest.mark.parametrize("family",["TE","TM","all"])
def test_guided_real_axis_is_explicit_and_source_channel_is_retained(family):
    b=lamina.enumerate_guided_modes(lamina.Stack(2.25,[(12.0,.5e-6)],2.25),
        lamina.GuidedRequest(1.55e-6,family=family),strict=True)
    before=b.to_json()
    f=b.refine_beta(0)
    assert f.real_axis_enforced and f.beta_rad_per_m.imag==0.0
    assert f.source_channel==("coupled" if family=="all" else family)
    assert lamina.BetaRefinement.from_json(f.to_json())==f
    assert b.to_json()==before


def test_genuinely_coupled_material_stays_explicitly_unsupported():
    core=lamina.Uniaxial(4.,6.25,lamina.Rotation.from_optic_axis(.6,.7))
    b=lamina.enumerate_guided_modes(lamina.Stack(1.,[(core,.8e-6)],2.1),
        lamina.GuidedRequest(1e-6,family="all"),strict=True)
    before=b.to_json()
    with pytest.raises(lamina.RefinementFailed,match="Unsupported"):
        b.refine_beta(0)
    assert b.to_json()==before


def test_existing_fields_are_unchanged_by_explicit_finishing(weak):
    z=np.array([-1e-7,1e-6,2.1e-6,2.5e-6,3.3e-6])
    before=tuple(x.tobytes() for x in weak.field_arrays(z,modes=[0]))
    weak.refine_beta(0)
    after=tuple(x.tobytes() for x in weak.field_arrays(z,modes=[0]))
    assert before==after


def test_explicit_field_node_is_not_silently_relocated():
    b=lamina.enumerate_guided_modes(lamina.Stack(2.25,[(12.0,.5e-6)],2.25),
        lamina.GuidedRequest(1.55e-6,family="TE"),strict=True)
    with pytest.raises(lamina.RefinementFailed):
        b.refine_beta(1,matching_z_m=.25e-6)
