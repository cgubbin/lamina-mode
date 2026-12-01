"""N5 from Python: continuation with a radius from the certified ladder."""

from __future__ import annotations

import numpy as np
import pytest

import lamina

LAM = 1.55e-6
SI, OX = 12.11, 2.085


def coupler(gap: float) -> lamina.Stack:
    w = 0.45e-6
    return lamina.Stack(left=OX, layers=[(SI, w), (OX, gap), (SI, w)], right=OX)


def fresh(stack: lamina.Stack, wavelength: float, family: str = "TE") -> lamina.GuidedBasis:
    return lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(wavelength_m=wavelength, family=family)
    )


WAVELENGTHS = np.linspace(1.56e-6, 1.65e-6, 10)


@pytest.mark.parametrize("family", ["TE", "TM"])
def test_every_slab_mode_follows_its_branch(family):
    stack = lamina.Stack(left=OX, layers=[(SI, 1.0e-6)], right=OX)
    basis = fresh(stack, LAM, family)
    assert basis.is_complete and len(basis.modes) >= 3
    last = fresh(stack, WAVELENGTHS[-1], family)
    for mode in basis.modes:
        path = basis.continue_mode(mode.index, WAVELENGTHS)
        if mode.index >= len(last.modes):
            # Cut off inside the sweep: the continuation stops, never jumps.
            assert path.stop_kind is not None
            continue
        assert path.stop_kind is None, path.stop_cause
        expected = [fresh(stack, w, family).modes[mode.index].n_eff for w in WAVELENGTHS]
        np.testing.assert_allclose(path.n_eff, expected, rtol=1e-9)
        assert all(r < 1.0 for r in path.radii)


def test_coupler_supermodes_are_never_swapped():
    basis = fresh(coupler(0.5e-6), LAM)
    for i in (0, 1):
        path = basis.continue_mode(i, WAVELENGTHS)
        assert path.stop_kind is None, path.stop_cause
        expected = [fresh(coupler(0.5e-6), w).modes[i].n_eff for w in WAVELENGTHS]
        np.testing.assert_allclose(path.n_eff, expected, rtol=1e-9)


def test_an_unresolvable_pair_stops_rather_than_swapping():
    # split/beta ~ 1.6e-9 at a 1.5 µm gap: the pair is at the edge of resolution.
    basis = fresh(coupler(1.5e-6), LAM)
    assert basis.is_complete
    for i in (0, 1):
        path = basis.continue_mode(i, WAVELENGTHS)
        reached = ~np.isnan(path.n_eff)
        for k in np.flatnonzero(reached):
            other = fresh(coupler(1.5e-6), WAVELENGTHS[k]).modes
            # Wherever it reached, it is on its own branch, never its partner's.
            assert abs(path.n_eff[k] - other[i].n_eff) <= abs(path.n_eff[k] - other[1 - i].n_eff)
        if not reached.all():
            assert path.stop_kind in ("neighbour_unresolved", "prediction_uncertain"), path.stop_cause


def tilted_film(right: float) -> lamina.Stack:
    # Uniaxial film, optic axis tilted 0.1 rad from x towards y: TE and TM mix,
    # so every mode is hybrid. With equal claddings the slab is mirror
    # symmetric and the TE0-like (even Ey) and TM0-like (odd Ex) modes still
    # cross near 1.46 µm: their eps_xy coupling integrates to zero. Unequal
    # claddings break the symmetry: an anticrossing near 1.48 µm with a gap of
    # about 1.8e-4 (both found by scanning).
    film = lamina.Uniaxial(4.0, 6.0, optic_axis=(np.pi / 2, 0.1))
    return lamina.Stack(left=2.0, layers=[(film, 1.0e-6)], right=right)


def top_two_branches(stack: lamina.Stack, wavelengths: np.ndarray) -> tuple[lamina.GuidedSweep, list]:
    request = lamina.GuidedRequest(wavelength_m=wavelengths[0], family="all")
    sweep = lamina.sweep_wavelength(stack, request, wavelengths)
    assert all("hybrid" in b.labels for b in sweep.bases)
    branches = []
    for mode in [m for m in sweep.modes if m.born == 0][:2]:
        assert mode.lost_at is None, mode
        n = np.array([sweep.bases[k].modes[i].n_eff.real for k, i in enumerate(mode.indices)])
        path = sweep.bases[0].continue_mode(mode.indices[0], wavelengths[1:])
        np.testing.assert_allclose(n[1:], path.n_eff.real, rtol=1e-9)
        branches.append((mode, n))
    return sweep, branches


def test_hybrid_sweep_follows_branches_through_a_symmetry_protected_crossing():
    wavelengths = np.linspace(1.3e-6, 1.6e-6, 13)
    sweep, ((first, a), (second, b)) = top_two_branches(tilted_film(2.0), wavelengths)
    difference = a - b
    assert difference[0] > 0 > difference[-1], difference  # the branches cross
    # By order, the identities would swap: after the crossing each branch is
    # the other position in the counted basis.
    assert first.indices[0] == 0 and first.indices[-1] == 1
    assert second.indices[0] == 1 and second.indices[-1] == 0


def test_hybrid_sweep_follows_branches_through_an_anticrossing():
    wavelengths = np.linspace(1.35e-6, 1.6e-6, 11)
    sweep, ((first, a), (second, b)) = top_two_branches(tilted_film(2.25), wavelengths)
    gaps = a - b
    inner = int(np.argmin(gaps))
    assert 0 < inner < len(gaps) - 1, gaps  # the narrowest gap lies inside the sweep
    assert np.all(gaps > 0)  # branches of an anticrossing never cross
    assert first.indices == (0,) * len(wavelengths)


def test_hybrid_modes_need_isotropic_claddings():
    film = lamina.Uniaxial(4.0, 6.25, optic_axis=(0.6, 0.7))
    clad = lamina.Diagonal(2.25, 2.3, 2.4)  # anisotropic, but TE and TM stay separate
    stack = lamina.Stack(left=1.0, layers=[(film, 0.5e-6)], right=clad)
    basis = lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(wavelength_m=1.0e-6, family="all")
    )
    if not basis.modes:
        pytest.skip("no guided mode in this window")
    with pytest.raises(lamina.InvalidInput, match="isotropic"):
        basis.continue_mode(0, [1.01e-6])


def test_incomplete_bases_and_tabulated_materials_are_refused():
    stack = lamina.Stack(left=1.0, layers=[(4.0, 2e-6)], right=2.25)
    partial = lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(family="TE", wavelength_m=1e-6, max_subdivisions=0)
    )
    with pytest.raises(lamina.InvalidInput, match="complete"):
        partial.continue_mode(0, [1.01e-6])
    table = lamina.Stack(
        left=1.0, layers=[(lamina.Tabulated([0.9e-6, 1.2e-6], [4.0, 4.0]), 1e-6)], right=1.0
    )
    basis = fresh(table, 1.0e-6)
    with pytest.raises(lamina.InvalidInput, match="tabulated"):
        basis.continue_mode(0, [1.01e-6])
