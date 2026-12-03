"""Lossy air/SiC interface: TM dispersion, boundary condition and fields."""
import argparse
import cmath
import json
import math
from pathlib import Path
import lamina
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    c, ft, fl, gamma = 299792458.0, 23.79e12, 29.07e12, .1428e12
    material = lamina.Lorentz(6.7, ((6.7*((fl/ft)**2-1), 2*math.pi*ft/c,
                                     2*math.pi*gamma/c),))
    stack = lamina.Stack(left=1., layers=[], right=material)
    rows = []
    field = None
    for wavelength in np.linspace(10.8e-6, 12e-6, 13):
        eps = material.relative_permittivity_at(float(wavelength))
        k0 = 2*math.pi/wavelength
        expected = k0*cmath.sqrt(eps/(eps+1))
        window, _ = lamina.chart_window_covering(stack, float(wavelength),
            ((.98*expected.real, 1.02*expected.real),
             (.8*expected.imag, 1.2*expected.imag)), ("proper", "proper"))
        basis = lamina.modal_basis(stack, float(wavelength), "TM", window)
        assert basis.status == "complete" and basis.found == 1
        beta = basis.modes[0].beta_rad_per_m
        qs = [cmath.sqrt(x*k0*k0-beta*beta) for x in (1, eps)]
        qs = [q if q.imag > 0 else -q for q in qs]
        defect = abs(qs[0]+qs[1]/eps)/(abs(qs[0])+abs(qs[1]/eps))
        error = abs(beta-expected)/abs(expected)
        assert error < 1e-8 and defect < 1e-8 and beta.imag > 0
        if abs(wavelength-11.3e-6) < 1e-12:
            z = np.concatenate((np.linspace(-3e-6, -1e-9, 200),
                                np.linspace(1e-9, 3e-6, 200)))
            e, h = basis.field_arrays(z)
            assert e.shape == h.shape == (1, len(z), 3)
            assert np.isfinite(e).all() and np.isfinite(h).all()
            field = (z, np.linalg.norm(e[0], axis=1))
        rows.append({"wavelength_m": float(wavelength), "epsilon": [eps.real, eps.imag],
                     "beta_rad_per_m": [beta.real, beta.imag],
                     "relative_beta_error": error, "tm_interface_residual": defect,
                     "power_propagation_length_m": 1/(2*beta.imag)})
    assert field is not None
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    wave = [x["wavelength_m"]*1e6 for x in rows]
    ax[0].plot(wave, [x["beta_rad_per_m"][0]*x["wavelength_m"]/(2*math.pi) for x in rows], "o-")
    ax[0].set(xlabel="Vacuum wavelength (µm)", ylabel="Re(beta/k0)", title="Air / SiC, TM")
    ax[1].plot(wave, [x["power_propagation_length_m"]*1e6 for x in rows], "o-")
    ax[1].set(xlabel="Vacuum wavelength (µm)", ylabel="Intensity propagation length (µm)")
    z, ef = field
    ax[2].plot(z*1e6, ef/ef.max())
    ax[2].axvspan(0, 3, alpha=.12, color="C0")
    ax[2].set(xlabel="Normal position z (µm)", ylabel="Relative |E|", title="Wavelength 11.3 µm")
    fig.savefig(out/"sic.png", dpi=180)
    (out/"sic.json").write_text(json.dumps(rows, indent=2)+"\n")
    print("Verified", len(rows), "surface-mode points; maximum relative beta error:",
          max(x["relative_beta_error"] for x in rows))

if __name__ == "__main__":
    main()
