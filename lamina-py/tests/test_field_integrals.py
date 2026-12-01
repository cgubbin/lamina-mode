"""mode-field-integrals from Python: closed-form region integrals against
independent quantities (unit power, the certified group index, and quadrature
of sampled fields)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import lamina

WAVELENGTH = 1.55e-6
LEFT, RIGHT = 1.0, 2.085  # air over silica
LAYERS = [(12.11, 0.22e-6), (3.9, 0.15e-6)]  # silicon, then a nitride-like film
C = 299_792_458.0


@pytest.fixture(scope="module", params=["TE", "TM"])
def basis(request):
    stack = lamina.Stack(left=LEFT, layers=LAYERS, right=RIGHT)
    b = lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(wavelength_m=WAVELENGTH, family=request.param)
    )
    assert b.is_complete and len(b.modes) >= 1
    return b


def test_power_flux_sums_to_unit_power(basis):
    for mode in basis.modes:
        r = basis.field_integrals(mode.index)
        assert r.values.shape == (1, len(LAYERS) + 2)
        assert r.values[0].real.sum() == pytest.approx(1.0, abs=1e-12)
        assert r.boundaries_m == pytest.approx([0.0, 0.22e-6, 0.37e-6], abs=1e-18)


def test_energy_over_power_is_the_group_index(basis):
    for mode in basis.modes:
        r = basis.field_integrals(
            mode.index, forms=("electric_energy", "magnetic_energy", "power_flux")
        )
        we, wm, p = r.values.real.sum(axis=1)
        n_g = basis.group_index(mode.index).value
        assert C * (we + wm) / p == pytest.approx(n_g, rel=1e-9)


def test_custom_weight_matches_sampled_quadrature(basis):
    eye = np.zeros((6, 6), dtype=complex)
    eye[0, 0] = eye[1, 1] = eye[2, 2] = 1.0
    k0 = basis.k0_rad_per_m
    mode = basis.modes[0]
    r = basis.field_integrals(mode.index, forms=({"form": "custom", "weight": eye},))
    n = mode.n_eff.real
    edges = [0.0, 0.22e-6, 0.37e-6]
    reach = [20.0 / (k0 * math.sqrt(n * n - eps)) for eps in (LEFT, RIGHT)]
    # Each region's end points are its one-sided limits: the start from +z,
    # the end from -z (E_z jumps across interfaces in TM).
    spans = [(-reach[0], 0.0), (0.0, edges[1]), (edges[1], edges[2]), (edges[2], edges[2] + reach[1])]
    for region, (a, b) in enumerate(spans):
        z = np.linspace(a, b, 20_001)
        e = basis.sample_fields(mode.index, z).electric_v_per_m.copy()
        e[-1] = basis.sample_fields(mode.index, [b], side="-z").electric_v_per_m[0]
        density = np.sum(np.abs(e) ** 2, axis=1)
        h = (b - a) / (len(z) - 1)
        simpson = h / 3 * (density[0] + 4 * density[1:-1:2].sum() + 2 * density[2:-1:2].sum() + density[-1])
        assert r.values[0, region].real == pytest.approx(simpson, rel=1e-8), region


def test_record_round_trips(basis):
    r = basis.field_integrals(0, forms=("power_flux", "cross"))
    again = lamina.FieldIntegrals.from_json(r.to_json())
    assert again.canonical_hash() == r.canonical_hash()
    np.testing.assert_array_equal(again.values, r.values)


def test_invalid_forms_raise(basis):
    with pytest.raises(lamina.InvalidInput):
        basis.field_integrals(0, forms=({"form": "custom", "weight": np.eye(5)},))
    bad = np.zeros((6, 6), dtype=complex)
    bad[0, 0] = np.nan
    with pytest.raises(lamina.InvalidInput):
        basis.field_integrals(0, forms=({"form": "custom", "weight": bad},))
    with pytest.raises(lamina.InvalidInput):
        basis.field_integrals(0, forms=("not_a_form",))


# Modal bases: integrals at the basis's own (unconjugated) normalisation.

MB_WAVELENGTH = 1.0e-6
MB_K0 = 2.0 * math.pi / MB_WAVELENGTH
MB_A, MB_GAP = 0.35e-6, 0.45e-6


@pytest.mark.parametrize("polarisation", ["TE", "TM"])
def test_modal_basis_cross_is_the_identity(polarisation):
    walled = lamina.Stack(
        2.25,
        [(4.0, 2 * MB_A)],
        2.25,
        lamina.Wall("pec", -MB_GAP),
        lamina.Wall("pec", 2 * MB_A + MB_GAP),
    )
    window = lamina.BetaWindow.forward(2.1 * MB_K0, 3.0 * MB_K0, 0.05 * MB_K0)
    b = lamina.modal_basis(walled, MB_WAVELENGTH, polarisation, window)
    n = min(len(b.modes), 4)
    assert n >= 2
    for i in range(n):
        for j in range(n):
            r = b.field_integrals(i, j)
            assert r.values.shape == (1, 3)
            expected = 1.0 if i == j else 0.0
            assert abs(r.values[0].sum() - expected) < 1e-9, (i, j)


def test_modal_basis_refuses_leaky_modes_and_pml_sides():
    open_slab = lamina.Stack(2.25, [(4.0, 2 * MB_A)], 2.25)
    b = lamina.modal_basis(open_slab, MB_WAVELENGTH, "TE", lamina.ChartWindow((-3.0, 0.35), (-2.9, 0.4)))
    leaky = [m.index for m in b.modes if "improper" in m.sheet]
    guided = [m.index for m in b.modes if "improper" not in m.sheet]
    assert leaky and guided
    assert abs(b.field_integrals(guided[0]).values[0].sum() - 1.0) < 1e-9
    with pytest.raises(lamina.InvalidInput, match="decay"):
        b.field_integrals(leaky[0])

    pml = lamina.Stack(
        2.25,
        [(4.0, 2 * MB_A)],
        2.25,
        lamina.Pml(-0.1e-6, 0.75e-6, 2.0, 1 + 3j, "pec"),
        lamina.Pml(2 * MB_A + 0.1e-6, 0.75e-6, 2.0, 1 + 3j, "pec"),
    )
    window = lamina.BetaWindow((1.0 * MB_K0, 2.03 * MB_K0), (-0.031 * MB_K0, 1.0 * MB_K0))
    p = lamina.modal_basis(pml, MB_WAVELENGTH, "TE", window)
    with pytest.raises(lamina.UnsupportedTermination):
        p.field_integrals(0)


@pytest.mark.parametrize(("gap", "closed_tol", "sampled_tol"), [(0.2e-6, 1e-13, 1e-9), (0.5e-6, 1e-12, 1e-9), (1.0e-6, 1e-6, 1e-6)])
def test_coupler_supermodes_keep_unit_power(gap, closed_tol, sampled_tol):
    """Spike 2.4: near-degenerate supermodes of a Si/SiO2 coupler. Closed-form
    and sampled power stay at 1 W/m to ~1e-11 for practical gaps and degrade
    only as splitting/beta approaches 1e-6 (design.md, near-degenerate
    conditioning)."""
    w, si, ox, lam = 0.45e-6, 12.11, 2.085, 1.55e-6
    stack = lamina.Stack(left=ox, layers=[(si, w), (ox, gap), (si, w)], right=ox)
    b = lamina.enumerate_guided_modes(stack, lamina.GuidedRequest(wavelength_m=lam, family="TE"))
    assert b.is_complete
    edges = [0.0, w, w + gap, 2 * w + gap]
    for m in (0, 1):
        n = b.modes[m].n_eff.real
        reach = 40 / (b.k0_rad_per_m * math.sqrt(n * n - ox))
        spans = [(-reach, 0.0)] + [(edges[i], edges[i + 1]) for i in range(3)] + [(edges[3], edges[3] + reach)]
        power = 0.0
        for a, c in spans:
            z = np.linspace(a, c, 4001)
            e, h = (x.copy() for x in b.field_arrays(z, modes=[m]))
            end = b.field_arrays([c], modes=[m], side="-z")
            e[0, -1], h[0, -1] = end[0][0, 0], end[1][0, 0]
            s_x = 0.5 * np.real(e[0, :, 1] * np.conj(h[0, :, 2]) - e[0, :, 2] * np.conj(h[0, :, 1]))
            step = (c - a) / (len(z) - 1)
            power += step / 3 * (s_x[0] + 4 * s_x[1:-1:2].sum() + 2 * s_x[2:-1:2].sum() + s_x[-1])
        assert abs(power - 1) < sampled_tol
        assert abs(b.field_integrals(m).values[0].real.sum() - 1) < closed_tol
