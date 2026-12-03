"""Guided slab: analytic dispersion and physical thickness derivative checks."""
import argparse
import json
import math
from pathlib import Path
import lamina
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def solve(d):
    stack = lamina.Stack(left=1.0, layers=[lamina.Layer.from_index(2.0, d)], right=1.0)
    return lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(wavelength_m=1.55e-6, family="TE"), strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    d, k0 = 300e-9, 2*math.pi/1.55e-6
    basis = solve(d)
    neff = basis.n_eff[0].real
    v = k0*d/2*math.sqrt(3)
    lo, hi = 0.0, min(v, math.pi/2)*(1-1e-14)
    for _ in range(100):
        u = (lo+hi)/2
        if u*math.tan(u) > math.sqrt(max(0.0, v*v-u*u)):
            hi = u
        else:
            lo = u
    analytic = math.sqrt(4 - (2*u/(d*k0))**2)
    assert abs(neff-analytic) < 1e-9
    slope = basis.n_eff_sensitivity(0, lamina.Parameter.thickness(0)).real
    checks = []
    for h in (1e-9, 0.3e-9, 0.1e-9):
        fd = (solve(d+h).n_eff[0].real-solve(d-h).n_eff[0].real)/(2*h)
        checks.append({"step_m": h, "derivative_per_m": fd,
                       "relative_error": abs(fd-slope)/abs(slope)})
    assert min(x["relative_error"] for x in checks) < 1e-6
    z = np.linspace(-1e-6, 1.3e-6, 401)
    e, hfield = basis.field_arrays(z)
    assert e.shape == hfield.shape == (len(basis.n_eff), len(z), 3)
    assert np.isfinite(e).all() and np.isfinite(hfield).all()
    field = np.linalg.norm(e[0], axis=1)
    ds = np.linspace(250e-9, 350e-9, 21)
    ns = np.array([solve(x).n_eff[0].real for x in ds])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    ax[0].plot(z*1e6, field/field.max())
    ax[0].axvspan(0, d*1e6, color="C0", alpha=.12)
    ax[0].set(xlabel="Normal position z (µm)", ylabel="Relative |E|", title="TE0, wavelength 1550 nm")
    ax[1].plot(ds*1e9, ns, label="Lamina")
    ax[1].plot(ds*1e9, neff+slope*(ds-d), "--", label="Local thickness derivative")
    ax[1].set(xlabel="Slab thickness (nm)", ylabel="Effective index")
    ax[1].legend()
    fig.savefig(out/"slab.png", dpi=180)
    data = {"wavelength_m": 1.55e-6, "thickness_m": d, "core_index": 2,
            "exterior_index": 1, "n_eff": neff, "analytic_n_eff": analytic,
            "sensitivity_per_m": slope, "finite_difference_checks": checks,
            "field_shape": list(e.shape)}
    (out/"slab.json").write_text(json.dumps(data, indent=2)+"\n")
    print(json.dumps(data, indent=2))

if __name__ == "__main__":
    main()
