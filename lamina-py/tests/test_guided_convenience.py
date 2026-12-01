"""python-guided-convenience: index layers, mode selection that separates
physical absence from incomplete search, strict enumeration, power fractions
and effective-index sensitivities."""

from __future__ import annotations

import numpy as np
import pytest

import lamina

WAVELENGTH = 1.55e-6
N_SI, N_SIO2 = 3.48, 1.444
THICKNESS = 0.22e-6


def soi(family: str = "TE", **kwargs) -> lamina.GuidedBasis:
    stack = lamina.Stack(
        left=lamina.Material.from_index(N_SIO2),
        layers=[lamina.Layer.from_index(N_SI, THICKNESS)],
        right=lamina.Material.from_index(N_SIO2),
    )
    return lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(wavelength_m=WAVELENGTH, family=family), **kwargs
    )


def test_index_and_permittivity_stacks_agree():
    by_index = soi()
    by_eps = lamina.enumerate_guided_modes(
        lamina.Stack(left=N_SIO2**2, layers=[(N_SI**2, THICKNESS)], right=N_SIO2**2),
        lamina.GuidedRequest(wavelength_m=WAVELENGTH, family="TE"),
    )
    np.testing.assert_array_equal(by_index.n_eff, by_eps.n_eff)
    assert by_index.input_hash == by_eps.input_hash


@pytest.mark.parametrize("n", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_index_raises(n):
    with pytest.raises(lamina.InvalidInput):
        lamina.Material.from_index(n)


def test_mode_selection_and_physical_absence():
    basis = soi()  # 220 nm SOI at 1550 nm: TE0 only
    te0 = basis.mode("TE", 0)
    assert te0.label == "TE" and te0.index == 0
    with pytest.raises(lamina.ModeAbsent):
        basis.mode("TE", 1)
    with pytest.raises(lamina.ModeAbsent):
        basis.mode("TM", 0)  # a TE-family basis holds no TM modes
    with pytest.raises(lamina.InvalidInput):
        basis.mode("quasi-TE", 0)


def test_an_incomplete_search_is_not_absence():
    stack = lamina.Stack(left=1.0, layers=[(4.0, 2e-6)], right=2.25)
    request = lamina.GuidedRequest(family="TE", wavelength_m=1e-6, max_subdivisions=0)
    basis = lamina.enumerate_guided_modes(stack, request)
    assert basis.completeness == "partial"
    with pytest.raises(lamina.EnumerationIncomplete) as error:
        basis.mode("TE", basis.expected - 1)
    assert error.value.gaps == basis.unresolved and error.value.completeness == "partial"
    assert not isinstance(error.value, lamina.ModeAbsent)
    # A mode above every gap keeps its certified order.
    top = max(g.abs_beta_rad_per_m[1] for g in basis.unresolved)
    above = [m for m in basis.modes if abs(m.beta_rad_per_m) > top]
    for order, m in enumerate(above):
        assert basis.mode("TE", order) == m
    with pytest.raises(lamina.EnumerationIncomplete):
        lamina.enumerate_guided_modes(stack, request, strict=True)


def test_strict_complete_enumeration_returns_the_basis():
    assert soi(strict=True).is_complete


@pytest.mark.parametrize("family", ["TE", "TM", "all"])
def test_power_fractions_sum_to_one_and_match_the_sensitivity(family):
    basis = soi(family)
    for mode in basis.modes:
        fractions = basis.power_fractions(mode.index)
        assert fractions.shape == (3,)
        assert fractions.sum() == pytest.approx(1.0, abs=1e-12)
        assert fractions[1] > 0.5  # a silicon-confined mode
        if family != "all":
            s = basis.sensitivity(mode.index, lamina.Parameter.thickness(0))
            np.testing.assert_allclose(fractions, s.power_fractions, rtol=0, atol=1e-9)


@pytest.mark.parametrize("family", ["TE", "TM"])
def test_n_eff_sensitivities_match_finite_differences(family):
    basis = soi(family)
    n0 = basis.n_eff[0].real

    def n_eff(thickness=THICKNESS, wavelength=WAVELENGTH):
        b = lamina.enumerate_guided_modes(
            lamina.Stack(
                left=lamina.Material.from_index(N_SIO2),
                layers=[lamina.Layer.from_index(N_SI, thickness)],
                right=lamina.Material.from_index(N_SIO2),
            ),
            lamina.GuidedRequest(wavelength_m=wavelength, family=family),
        )
        return b.n_eff[0].real

    h = 1e-11
    fd_t = (n_eff(thickness=THICKNESS + h) - n_eff(thickness=THICKNESS - h)) / (2 * h)
    dn_t = basis.n_eff_sensitivity(0, lamina.Parameter.thickness(0))
    assert dn_t.real == pytest.approx(fd_t, rel=1e-6)
    fd_l = (n_eff(wavelength=WAVELENGTH + h) - n_eff(wavelength=WAVELENGTH - h)) / (2 * h)
    dn_l = basis.n_eff_sensitivity(0, lamina.Parameter.wavelength())
    assert dn_l.real == pytest.approx(fd_l, rel=1e-6)
    # Nondispersive: n_g = n_eff - λ dn_eff/dλ.
    assert n0 - WAVELENGTH * dn_l.real == pytest.approx(basis.group_index(0).value, rel=1e-8)


def test_pairing_docs_name_each_normalisation_and_form():
    for doc in (lamina.PowerNormalisation.__doc__, lamina.GuidedBasis.project_field.__doc__):
        assert "conjugated power overlap" in " ".join(doc.split())
    for doc in (lamina.PowerNormalisation.__doc__, lamina.ModalBasis.project_field.__doc__):
        assert "unconjugated" in " ".join(doc.split())
