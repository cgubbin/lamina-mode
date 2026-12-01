"""python-field-arrays: batched NumPy sampling and explicit interface sides."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import lamina

WAVELENGTH = 1.55e-6
LEFT, RIGHT = 1.0, 2.085
SI, FILM = 12.11, 3.9
D1, D2 = 0.22e-6, 0.15e-6


def stack() -> lamina.Stack:
    return lamina.Stack(left=LEFT, layers=[(SI, D1), (FILM, D2)], right=RIGHT)


@pytest.fixture(scope="module", params=["TE", "TM"])
def basis(request):
    b = lamina.enumerate_guided_modes(
        stack(), lamina.GuidedRequest(wavelength_m=WAVELENGTH, family=request.param)
    )
    assert b.is_complete
    return b


@pytest.fixture(scope="module")
def tm():
    return lamina.enumerate_guided_modes(
        stack(), lamina.GuidedRequest(wavelength_m=WAVELENGTH, family="TM")
    )


def grid(n: int = 10_000) -> np.ndarray:
    return np.linspace(-1.0e-6, D1 + D2 + 1.0e-6, n)


def test_batched_arrays_equal_record_sampling(basis):
    z = grid()
    e, h = basis.field_arrays(z)
    assert e.shape == h.shape == (len(basis.modes), len(z), 3)
    assert e.dtype == h.dtype == np.complex128
    for mode in basis.modes:
        p = basis.sample_fields(mode.index, z)
        np.testing.assert_array_equal(e[mode.index], p.electric_v_per_m)
        np.testing.assert_array_equal(h[mode.index], p.magnetic_a_per_m)


def test_mode_subset_and_order(basis):
    z = grid(101)
    order = list(reversed(range(len(basis.modes))))
    e, _ = basis.field_arrays(z, modes=order)
    full, _ = basis.field_arrays(z)
    np.testing.assert_array_equal(e, full[order])


@pytest.mark.parametrize("bad", [np.zeros((3, 2)), [0.0, float("nan")], [float("inf")]])
def test_invalid_positions_raise(basis, bad):
    with pytest.raises(lamina.InvalidInput):
        basis.field_arrays(bad)
    with pytest.raises(lamina.InvalidInput):
        basis.sample_fields(0, bad)


def test_invalid_side_raises(basis):
    with pytest.raises(lamina.InvalidInput):
        basis.field_arrays([0.0], side="up")


@pytest.mark.parametrize(
    ("interface", "below", "above"), [(0.0, LEFT, SI), (D1, SI, FILM), (D1 + D2, FILM, RIGHT)]
)
def test_tm_normal_field_jump(tm, interface, below, above):
    # Continuity of D_z: eps_below Ez(-z) = eps_above Ez(+z).
    for mode in tm.modes:
        minus = tm.sample_fields(mode.index, [interface], side="-z").electric_v_per_m[0, 2]
        plus = tm.sample_fields(mode.index, [interface], side="+z").electric_v_per_m[0, 2]
        assert abs(minus / plus - above / below) < 1e-12 * (above / below)
        # Tangential E and H are continuous across the interface.
        pm = tm.sample_fields(mode.index, [interface], side="-z")
        pp = tm.sample_fields(mode.index, [interface], side="+z")
        np.testing.assert_allclose(pm.electric_v_per_m[0, :2], pp.electric_v_per_m[0, :2], rtol=1e-12)
        np.testing.assert_allclose(pm.magnetic_a_per_m[0], pp.magnetic_a_per_m[0], rtol=1e-12)


def test_default_side_is_plus_z(tm):
    z = [0.0, D1, D1 + D2, 0.5 * D1]
    default = tm.sample_fields(0, z)
    plus = tm.sample_fields(0, z, side="+z")
    np.testing.assert_array_equal(default.electric_v_per_m, plus.electric_v_per_m)
    assert "interface_side" not in default.to_dict()


def test_one_ulp_from_an_interface_is_not_on_it(tm):
    # A position one ulp below D1 lies in the silicon: it must agree with the
    # -z limit, not jump to the film's side (as it did when positions were
    # classified after conversion to centimetres).
    below = np.nextafter(D1, 0.0)
    ez_below = tm.sample_fields(0, [below]).electric_v_per_m[0, 2]
    ez_minus = tm.sample_fields(0, [D1], side="-z").electric_v_per_m[0, 2]
    assert abs(ez_below - ez_minus) < 1e-9 * abs(ez_minus)


def test_minus_side_profiles_round_trip(tm):
    p = tm.sample_fields(0, [0.0, D1], side="-z")
    assert p.interface_side == "-z"
    again = lamina.GuidedProfile.from_json(p.to_json())
    assert again.interface_side == "-z"
    assert again.canonical_hash() == p.canonical_hash()


def test_threaded_sampling_matches_serial():
    bases = [
        lamina.enumerate_guided_modes(
            stack(), lamina.GuidedRequest(wavelength_m=w, family=f)
        )
        for w in (1.31e-6, 1.55e-6)
        for f in ("TE", "TM")
    ]
    z = grid(20_000)
    serial = [b.field_arrays(z) for b in bases]
    with ThreadPoolExecutor(max_workers=4) as pool:
        threaded = list(pool.map(lambda b: b.field_arrays(z), bases))
    for (es, hs), (et, ht) in zip(serial, threaded):
        np.testing.assert_array_equal(es, et)
        np.testing.assert_array_equal(hs, ht)


def test_modal_basis_arrays_and_sides():
    k0 = 2.0 * math.pi / 1.0e-6
    a, gap = 0.35e-6, 0.45e-6
    walled = lamina.Stack(
        2.25, [(4.0, 2 * a)], 2.25, lamina.Wall("pec", -gap), lamina.Wall("pec", 2 * a + gap)
    )
    b = lamina.modal_basis(walled, 1.0e-6, "TM", lamina.BetaWindow.forward(2.1 * k0, 3.0 * k0, 0.05 * k0))
    z = np.linspace(-gap, 2 * a + gap, 2001)
    e, h = b.field_arrays(z)
    for mode in b.modes:
        p = b.profile(mode.index, z)
        np.testing.assert_array_equal(e[mode.index], p.electric_v_per_m)
        np.testing.assert_array_equal(h[mode.index], p.magnetic_a_per_m)
    minus = b.profile(0, [0.0, 2 * a], side="-z")
    plus = b.profile(0, [0.0, 2 * a], side="+z")
    assert minus.region == ("gap", "layer") and plus.region == ("layer", "gap")
    ratio = minus.electric_v_per_m[:, 2] / plus.electric_v_per_m[:, 2]
    np.testing.assert_allclose(ratio, [4.0 / 2.25, 2.25 / 4.0], rtol=1e-12)
