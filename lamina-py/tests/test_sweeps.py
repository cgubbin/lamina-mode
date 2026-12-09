"""python-continuation: tracked sweeps with counted bases at every step."""

from __future__ import annotations

import numpy as np
import pytest

import lamina

WAVELENGTH = 1.0e-6
CLAD, CORE = 2.25, 4.0


def slab(thickness: float, core=CORE) -> lamina.Stack:
    return lamina.Stack(left=CLAD, layers=[(core, thickness)], right=CLAD)


def te() -> lamina.GuidedRequest:
    return lamina.GuidedRequest(wavelength_m=WAVELENGTH, family="TE")


# Symmetric slab TE cutoff of order m: d = m λ / (2 √(εc − εs)); TE1 at 0.378 µm.
THICKNESSES = [0.70e-6, 0.60e-6, 0.50e-6, 0.42e-6, 0.36e-6, 0.30e-6]


def test_thickness_sweep_matches_fresh_solves_and_reports_cutoff():
    stacks = [slab(t) for t in THICKNESSES]
    sweep = lamina.track_guided_modes(
        stacks, te(), parameter=lamina.Parameter.thickness(0), values=THICKNESSES
    )
    assert len(sweep.bases) == len(THICKNESSES)
    for basis, stack in zip(sweep.bases, stacks):
        fresh = lamina.enumerate_guided_modes(stack, te())
        np.testing.assert_array_equal(basis.n_eff, fresh.n_eff)
        assert basis.input_hash == fresh.input_hash
    by_birth = {(m.born, m.indices[m.born]): m for m in sweep.modes}
    te0, te1 = by_birth[(0, 0)], by_birth[(0, 1)]
    assert te0.indices == (0,) * len(THICKNESSES) and te0.lost_at is None
    # TE1 exists down to 0.42 µm and is certified absent at 0.36 µm.
    assert te1.indices[:4] == (1, 1, 1, 1)
    assert te1.lost_at == 4 and te1.cause == "cutoff"
    assert all(i is None for i in te1.indices[4:])
    n = sweep.n_eff
    assert np.isnan(n[1, 4:]).all() and not np.isnan(n[0]).any()


def test_ambiguity_is_reported_not_resolved_by_order():
    # Every pair with any overlap is plausible under a vanishing minimum and a
    # margin larger than any score difference. The slab is asymmetric so TE0
    # and TE1 overlap at all (in a symmetric slab parity makes it zero).
    def asymmetric(t):
        return lamina.Stack(left=1.0, layers=[(CORE, t)], right=CLAD)

    stacks = [asymmetric(0.7e-6), asymmetric(0.69e-6)]
    sweep = lamina.track_guided_modes(
        stacks, te(), minimum_overlap_w_per_m=1e-12, ambiguity_margin=10.0
    )
    lost = [m for m in sweep.modes if m.born == 0]
    assert lost and all(m.lost_at == 1 and m.cause == "ambiguous" for m in lost)
    assert all(m.indices[1] is None for m in lost)


def test_new_modes_are_followed_from_where_they_appear():
    stacks = [slab(t) for t in reversed(THICKNESSES)]
    sweep = lamina.track_guided_modes(stacks, te())
    born_later = [m for m in sweep.modes if m.born > 0]
    assert born_later and all(m.indices[: m.born] == (None,) * m.born for m in born_later)


def film_te_tm(wavelength: float) -> tuple[float, float]:
    out = []
    for family in ("TE", "TM"):
        b = lamina.enumerate_guided_modes(
            film(), lamina.GuidedRequest(wavelength_m=wavelength, family=family)
        )
        out.append(b.n_eff[0].real)
    return out[0], out[1]


def film() -> lamina.Stack:
    # A diagonal (separable) film whose TE0 and TM0 cross near 2.1 µm: TE0 − TM0
    # runs from −0.0056 to +0.041 over 0.4–3 µm (found by scanning, not assumed).
    return lamina.Stack(left=2.0, layers=[(lamina.Diagonal(6.0, 4.0, 4.0), 1.0e-6)], right=2.0)


def test_wavelength_sweep_keeps_labels_through_a_te_tm_crossing():
    wavelengths = np.linspace(0.4e-6, 3.0e-6, 14)
    gaps = [np.subtract(*film_te_tm(w)) for w in wavelengths]
    assert min(gaps) < 0 < max(gaps), "the sweep must contain a TE0/TM0 crossing"
    sweep = lamina.sweep_wavelength(
        film(), lamina.GuidedRequest(wavelength_m=wavelengths[0], family="all"), wavelengths
    )
    for label in ("TE", "TM"):
        mode = next(m for m in sweep.modes if m.label == label and m.born == 0)
        assert mode.lost_at is None
        own = [
            lamina.enumerate_guided_modes(
                film(), lamina.GuidedRequest(wavelength_m=w, family=label)
            ).n_eff[0]
            for w in wavelengths
        ]
        traced = [sweep.bases[k].modes[i].n_eff for k, i in enumerate(mode.indices)]
        assert all(sweep.bases[k].modes[i].label == label for k, i in enumerate(mode.indices))
        np.testing.assert_allclose(traced, own, rtol=1e-9)


def test_wavelength_sweep_reports_cutoff():
    # Longer wavelengths thin the slab optically: TE1 cuts off at λ = 1.75 µm.
    sweep = lamina.sweep_wavelength(slab(0.7e-6), te(), [1.0e-6, 1.5e-6, 2.0e-6])
    te1 = next(m for m in sweep.modes if m.born == 0 and m.indices[0] == 1)
    assert te1.lost_at == 2 and te1.cause == "cutoff"


def test_invalid_sweeps_raise():
    with pytest.raises(lamina.InvalidInput):
        lamina.track_guided_modes([], te())
    with pytest.raises(lamina.InvalidInput):
        lamina.track_guided_modes([slab(0.7e-6)], te(), parameter=lamina.Parameter.thickness(0))
    with pytest.raises(lamina.InvalidInput):
        lamina.track_guided_modes(
            [slab(0.7e-6), slab(0.6e-6)], te(), lamina.Parameter.thickness(0), [0.7e-6]
        )

@pytest.mark.parametrize("with_prediction", [False, True])
def test_coarse_scalar_step_does_not_swap_identity_or_invent_fundamental_cutoff(with_prediction):
    wavelength = 3.8e-6
    def asymmetric(t):
        return lamina.Stack(3.426**2, [(4.027**2, t)], 1.)
    values = [3.e-6, 1.2e-6]
    kwargs = dict(parameter=lamina.Parameter.thickness(0), values=values) if with_prediction else {}
    result = lamina.track_guided_modes([asymmetric(t) for t in values],
        lamina.GuidedRequest(wavelength_m=wavelength, family="TE"), **kwargs)
    assert all(b.is_complete for b in result.bases)
    assert len(result.bases[0].modes) == 4 and len(result.bases[1].modes) == 2
    fundamental = next(m for m in result.modes if m.born == 0 and m.indices[0] == 0)
    assert fundamental.cause == "ambiguous"
    assert fundamental.indices == (0, None)
    # No confident branch is allowed to jump scalar node order across this step.
    assert all(m.indices[0] == m.indices[1] for m in result.modes
               if m.born == 0 and m.indices[1] is not None)
    fine = lamina.track_guided_modes([asymmetric(t) for t in np.linspace(*values, 6)],
        lamina.GuidedRequest(wavelength_m=wavelength, family="TE"))
    assert next(m for m in fine.modes if m.born == 0 and m.indices[0] == 0).indices == (0,)*6


def test_unmatched_surviving_family_order_is_not_a_cutoff():
    result = lamina.track_guided_modes([slab(.7e-6), slab(.3e-6)], te(),
        minimum_overlap_w_per_m=10.)
    fundamental = next(m for m in result.modes if m.born == 0 and m.indices[0] == 0)
    higher = next(m for m in result.modes if m.born == 0 and m.indices[0] == 1)
    assert fundamental.cause == "unmatched"
    assert higher.cause == "cutoff"


def test_leaving_a_restricted_search_window_is_not_physical_cutoff():
    k0 = 2*np.pi/WAVELENGTH
    request = lamina.GuidedRequest(wavelength_m=WAVELENGTH, family="TE",
        abs_beta_rad_per_m=(1.8*k0, 2.1*k0))
    result = lamina.track_guided_modes([slab(.7e-6), slab(.3e-6)], request)
    assert result.bases[0].is_complete and result.bases[1].is_complete
    assert len(result.bases[0].modes) == 1 and len(result.bases[1].modes) == 0
    assert len(lamina.enumerate_guided_modes(slab(.3e-6), te()).modes) == 1
    assert result.modes[0].cause == "unmatched"
