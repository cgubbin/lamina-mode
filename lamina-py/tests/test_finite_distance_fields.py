"""Public SOI field reconstruction against independently converged scalar data."""
import json
from pathlib import Path
import numpy as np
import pytest
import lamina

DATA = json.loads((Path(__file__).parent / 'fixtures/soi_fields.json').read_text())['cases']
Z0 = 376.730313412

def soi(family, factor):
    wavelength = 1.55e-6 / factor
    core = lamina.Layer(lamina.Material(3.476**2), 220e-9)
    oxide = lamina.Material(1.444**2)
    guided = lamina.enumerate_guided_modes(lamina.Stack(oxide, [core], oxide), lamina.GuidedRequest(wavelength_m=wavelength, family=family))
    beta = float(guided.beta_rad_per_m[0].real)
    stack = lamina.Stack(lamina.Material(3.476**2), [lamina.Layer(oxide, 1.49e-6), core], oxide)
    window, _ = lamina.chart_window_covering(stack, wavelength, ((beta*.995, beta*1.005), (1e-6,5e3)), ('improper','proper'))
    return stack, wavelength, window

@pytest.mark.parametrize('reference', DATA, ids=[f"{r['family']}-{r['factor']}" for r in DATA])
def test_soi_fields_keep_the_substrate_and_explicit_qualification(reference):
    family, factor = reference['family'], reference['factor']
    stack, wavelength, window = soi(family, factor)
    if (family, factor) != ('TM', .95):
        with pytest.raises(lamina.FieldsFailed):
            lamina.modal_basis(stack, wavelength, family, window)
    basis = lamina.modal_basis(stack, wavelength, family, window, finite_distance_fields=True)
    assert basis.found == basis.expected == 1
    evidence = basis.modes[0].field_qualification
    assert evidence['kind'] == 'finite_distance'
    assert evidence['leakage_accuracy'] == 'not_established'
    assert evidence['relative_matching_defect'] < 1e-8
    assert evidence['matching_interface'] == 1
    assert basis.input.finite_distance_fields
    # All sample positions are finite; no tail truncation or clamping.
    z = np.r_[-.5e-6, 0., np.linspace(0.,1.49e-6,5), 1.49e-6+np.linspace(0.,.22e-6,5),1.71e-6,2.21e-6]
    profile = basis.profile(0, z)
    got = np.c_[profile.electric_v_per_m, Z0*profile.magnetic_a_per_m]
    expected = np.array(reference['six_fields'])
    expected = expected[:,:,0]+1j*expected[:,:,1]
    # Default +z traces at interfaces: normal E can jump. Compare each
    # independent region at its interior samples, plus exterior samples.
    indices = [0,3,4,5,8,9,10,13]
    norm = np.max(np.abs(expected))
    gauge = got[12,1 if family == 'TE' else 4]
    assert np.max(np.abs(got[indices]/gauge-expected[indices]))/norm < 1e-10
    assert profile.field_qualification == evidence
    restored = lamina.ModalProfile.from_json(profile.to_json())
    assert restored.field_qualification == evidence
    assert lamina.ModalBasis.from_json(basis.to_json()).modes[0].field_qualification == evidence
    assert lamina.ModalBasisInput.from_json(basis.input.to_json()).finite_distance_fields
    # Explicit one-sided interface sampling independently checks continuity.
    cuts = np.array([0.,1.49e-6,1.49e-6+220e-9])
    left, right = basis.profile(0,cuts,side='-z'), basis.profile(0,cuts,side='+z')
    e_scale = np.max(np.abs(profile.electric_v_per_m))
    h_scale = np.max(np.abs(profile.magnetic_a_per_m))
    assert np.max(np.abs(left.electric_v_per_m[:,:2]-right.electric_v_per_m[:,:2])) < 1e-8*e_scale
    assert np.max(np.abs(left.magnetic_a_per_m[:,:2]-right.magnetic_a_per_m[:,:2])) < 1e-8*h_scale

def test_strict_record_form_remains_unchanged_and_policy_enters_hash():
    stack, wavelength, window = soi('TE',1.)
    strict = lamina.ModalBasisInput(stack,wavelength,'TE',window).resolve()
    finite = lamina.ModalBasisInput(stack,wavelength,'TE',window,finite_distance_fields=True).resolve()
    assert 'finite_distance_fields' not in strict.to_dict()
    assert finite.to_dict()['finite_distance_fields'] is True
    assert strict.canonical_hash() != finite.canonical_hash()
