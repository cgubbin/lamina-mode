"""Symmetric SiC film: even/odd TM surface-phonon-polariton branches."""
import argparse
import math
import json
from pathlib import Path
import lamina
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parity_beta(eps, k0, d, odd):
    def f(beta):
        a = math.sqrt(beta*beta-k0*k0)
        b = math.sqrt(beta*beta-eps*k0*k0)
        t = math.tanh(b*d/2)
        return (1/t if odd else t)+eps*a/b
    lo, hi = k0*(1+1e-14), 2*k0
    while f(hi) > 0:
        hi *= 2
    for _ in range(100):
        mid = (lo+hi)/2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    c, ft, fl = 299792458., 23.79e12, 29.07e12
    wavelength = 11.3e-6
    k0 = 2*math.pi/wavelength
    material = lamina.Lorentz(6.7, ((6.7*((fl/ft)**2-1), 2*math.pi*ft/c, 0.),))
    eps = material.relative_permittivity_at(wavelength).real
    assert eps < -1
    single = k0*math.sqrt(eps/(eps+1))
    rows, profiles = [], []
    for d in np.array([.05,.1,.2,.35,.6,1.,1.7,3.,5.])*1e-6:
        roots = [parity_beta(eps, k0, d, odd) for odd in (False, True)]
        stack = lamina.Stack(1., [lamina.Layer(material, float(d))], 1.)
        row = {"thickness_m": float(d), "beta_rad_per_m": [], "relative_errors": [],
               "parity_defects": []}
        for j, target in enumerate(roots):
            radius = min(.15*abs(roots[1]-roots[0]), .15*(target-k0), .01*target)
            window, _ = lamina.chart_window_covering(stack, wavelength,
                ((target-radius, target+radius), (-radius, radius)), ("proper", "proper"))
            basis = lamina.modal_basis(stack, wavelength, "TM", window)
            assert basis.status == "complete" and basis.found == 1
            beta = basis.modes[0].beta_rad_per_m
            error = abs(beta-target)/target
            assert error < 1e-8
            z = np.linspace(.01*d, .99*d, 101)
            e, h = basis.field_arrays(z)
            assert np.isfinite(e).all() and np.isfinite(h).all()
            hy = h[0,:,1]
            defect = np.max(abs(hy-((-1)**j)*hy[::-1]))/np.max(abs(hy))
            assert defect < 1e-6
            row["beta_rad_per_m"].append(float(beta.real))
            row["relative_errors"].append(float(error))
            row["parity_defects"].append(float(defect))
            if abs(d-.2e-6) < 1e-12:
                zz = np.linspace(-.5e-6, d+.5e-6, 501)
                ee, hh = basis.field_arrays(zz)
                hh = hh[0,:,1]
                hh = hh * np.exp(-1j*np.angle(hh[np.argmax(abs(hh))]))
                profiles.append((zz, hh.real/np.max(abs(hh))))
        rows.append(row)
    final = np.array(rows[-1]["beta_rad_per_m"])
    assert np.max(abs(final/single-1)) < .002
    assert rows[0]["beta_rad_per_m"][0] < single < rows[0]["beta_rad_per_m"][1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for j, label in enumerate(("Even Hy", "Odd Hy")):
        ax[0].semilogx([x["thickness_m"]*1e6 for x in rows],
            [x["beta_rad_per_m"][j]/k0 for x in rows], "o-", label=label)
        z, h = profiles[j]
        ax[1].plot(z*1e6, h, label=label)
    ax[0].axhline(single/k0, color="k", linestyle="--", label="Single interface")
    ax[0].set(xlabel="SiC film thickness (µm)", ylabel="beta/k0", title="Coupled surface modes at 11.3 µm")
    ax[1].axvspan(0,.2,alpha=.12,color="C0")
    ax[1].set(xlabel="Normal position z (µm)", ylabel="Relative Hy (phase aligned)", title="200 nm film: opposite parity")
    for a in ax:
        a.legend()
    fig.savefig(out/"film-polaritons.png", dpi=180)
    data = {"wavelength_m": wavelength, "epsilon": eps, "damping": 0,
            "single_interface_beta_rad_per_m": single, "rows": rows}
    (out/"film-polaritons.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Film polariton parity/dispersion checks passed; thick-film relative defects:", abs(final/single-1))

if __name__ == "__main__":
    main()
