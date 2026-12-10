"""Lossless full-vector correspondence at fixed wavelength."""
import numpy as np
import pytest
import lamina


def slab(t):
    core = lamina.Biaxial(6.25, 4.8, 5.4,
        rotation=lamina.Rotation.from_optic_axis(.6, .7))
    return lamina.Stack(1.0, [(core, t)], 2.1)


def request():
    return lamina.GuidedRequest(wavelength_m=1e-6, family="all")


@pytest.mark.parametrize("prediction", [False, True])
def test_refined_geometry_sequence_matches_independent_counted_bases(prediction):
    values = np.linspace(.8e-6, .82e-6, 5)
    stacks = [slab(t) for t in values]
    kwargs = dict(parameter=lamina.Parameter.thickness(0), values=values) if prediction else {}
    sweep = lamina.track_guided_modes(stacks, request(), **kwargs)
    for basis, stack in zip(sweep.bases, stacks):
        fresh = lamina.enumerate_guided_modes(stack, request(), strict=True)
        np.testing.assert_allclose(basis.n_eff, fresh.n_eff, rtol=1e-8, atol=0)
    initial = [m for m in sweep.modes if m.born == 0]
    assert initial and all(m.lost_at is None for m in initial)
    for mode in initial:
        assert len(set(mode.indices)) == 1
    profile = sweep.bases[-1].sample_fields(0, np.linspace(-.2e-6, 1e-6, 13))
    assert np.isfinite(profile.electric_v_per_m).all()


def test_identical_coupled_bases_and_explicit_ambiguity():
    stack = slab(.8e-6)
    sweep = lamina.track_guided_modes([stack, stack], request())
    initial = [m for m in sweep.modes if m.born == 0]
    assert initial and all(m.lost_at is None for m in initial)
    ambiguous = lamina.track_guided_modes([stack, slab(.801e-6)], request(),
        minimum_overlap_w_per_m=1e-12, ambiguity_margin=10.)
    assert all(m.cause == "ambiguous" for m in ambiguous.modes if m.born == 0)


def test_coarse_character_exchange_is_not_a_confident_branch_swap():
    theta = np.deg2rad(5.)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    eps = rotation @ np.diag([2.211**2, 2.138**2, 2.211**2]) @ rotation.T
    def build(t):
        return lamina.Stack(1.444**2, [(lamina.TensorMaterial(eps), t)], 1.444**2)
    req = lamina.GuidedRequest(wavelength_m=1.55e-6, family="all")
    coarse = lamina.track_guided_modes([build(.6e-6), build(.7e-6)], req)
    initial = [m for m in coarse.modes if m.born == 0]
    assert initial
    assert any(m.cause == "ambiguous" for m in initial)
    assert all(m.indices[1] in (None, m.indices[0]) for m in initial)
    fine = lamina.track_guided_modes([build(t) for t in np.linspace(.6e-6, .7e-6, 11)], req)
    # Refinement can retain smooth branches; unresolved ones must remain explicit.
    for mode in fine.modes:
        if mode.born == 0 and mode.lost_at is None:
            assert len(set(mode.indices)) == 1
    assert any(m.born == 0 and m.lost_at is None for m in fine.modes)
