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


def test_hybrid_modes_cannot_be_continued_or_swept_yet():
    tilted = lamina.Stack(
        left=1.0,
        layers=[(lamina.Uniaxial(4.0, 6.25, optic_axis=(0.6, 0.7)), 0.5e-6)],
        right=1.0,
    )
    request = lamina.GuidedRequest(wavelength_m=1.0e-6, family="all")
    basis = lamina.enumerate_guided_modes(tilted, request)
    assert "hybrid" in basis.labels
    with pytest.raises(lamina.InvalidInput, match="B2"):
        basis.continue_mode(0, [1.01e-6])
    with pytest.raises(lamina.InvalidInput, match="B2"):
        lamina.sweep_wavelength(tilted, request, [1.0e-6, 1.01e-6])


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
