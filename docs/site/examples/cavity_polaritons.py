"""Ideal PEC/Lorentz/PEC cavity: independently checked classical polariton branches."""
import argparse
import math
import json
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
    c, ft, fl, epsinf, d = 299792458., 23.79e12, 29.07e12, 6.7, 4e-6
    kt = 2*math.pi*ft/c
    strength = epsinf*((fl/ft)**2-1)
    material = lamina.Lorentz(epsinf, ((strength,kt,0.),))
    def stack(m):
        return lamina.Stack(1., [lamina.Layer(m,d)], 1.,
            left_termination=lamina.Wall("pec",0.),
            right_termination=lamina.Wall("pec",d))
    coupled, bare = stack(material), stack(epsinf)
    rows, fields = [], []
    betas = np.linspace(1.3,3.2,21)*kt
    for i, target in enumerate(betas):
        q2 = (target*target+(math.pi/d)**2)/kt**2
        xs = np.sort(np.roots([epsinf,-(epsinf+strength+q2),q2]))
        frequencies = np.sqrt(xs)*ft
        row = {"beta_target_rad_per_m":float(target), "frequency_hz":frequencies.tolist(),
               "beta_solved_rad_per_m":[], "relative_beta_errors":[], "wall_defects":[]}
        window = lamina.BetaWindow((.995*target,1.005*target),(-.005*target,.005*target))
        for j,f in enumerate(frequencies):
            wavelength = c/f
            basis = lamina.modal_basis(coupled,float(wavelength),"TE",window)
            assert basis.status == "complete" and basis.found == 1
            beta = basis.modes[0].beta_rad_per_m
            error = abs(beta-target)/target
            assert error < 1e-8
            z = np.linspace(0,d,201)
            e,h = basis.field_arrays(z)
            assert np.isfinite(e).all() and np.isfinite(h).all()
            ey = e[0,:,1]
            boundary = max(abs(ey[0]),abs(ey[-1]))/max(abs(ey))
            assert boundary < 1e-7
            # Independent first standing-wave shape, after removing arbitrary complex scale.
            shape = np.sin(math.pi*z/d)
            scale = np.vdot(shape,ey)/np.vdot(shape,shape)
            assert np.max(abs(ey-scale*shape))/max(abs(ey)) < 1e-7
            row["beta_solved_rad_per_m"].append(float(beta.real))
            row["relative_beta_errors"].append(float(error))
            row["wall_defects"].append(float(boundary))
            if i == 10:
                fields.append((z,abs(ey)/max(abs(ey))))
        baref = ft*math.sqrt(q2/epsinf)
        control = lamina.modal_basis(bare,c/baref,"TE",window)
        assert control.status == "complete" and control.found == 1
        assert abs(control.modes[0].beta_rad_per_m-target)/target < 1e-8
        row["bare_cavity_frequency_hz"] = baref
        rows.append(row)
    fig, ax = plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for j,label in enumerate(("Lower polariton", "Upper polariton")):
        # Each marker uses an actual Lamina beta root, at an analytic reference frequency.
        ax[0].plot([x["beta_solved_rad_per_m"][j]/kt for x in rows],
                   [x["frequency_hz"][j]/1e12 for x in rows], "o-", label=label)
        z,e = fields[j]
        ax[1].plot(z*1e6,e,"--" if j else "-",label=label)
    ax[0].plot(betas/kt,[x["bare_cavity_frequency_hz"]/1e12 for x in rows],"k--",label="Uncoupled cavity")
    ax[0].axhline(ft/1e12,color="gray",linestyle=":",label="TO oscillator")
    ax[0].set(xlabel="In-plane beta / k_TO",ylabel="Frequency (THz)",title="4 µm PEC / Lorentz SiC / PEC cavity")
    ax[1].set(xlabel="Normal position z (µm)",ylabel="Relative |Ey|",title="Same standing-wave order, two polariton modes")
    for a in ax:
        a.legend(fontsize=8)
    fig.savefig(out/"cavity-polaritons.png",dpi=180)
    data = {"thickness_m":d,"epsilon_infinity":epsinf,"delta_epsilon":strength,
            "frequency_TO_hz":ft,"frequency_LO_hz":fl,"damping":0,
            "normal_mode_order":1,"rows":rows}
    (out/"cavity-polaritons.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Cavity polariton branches, uncoupled control, wall and field-shape checks passed")

if __name__ == "__main__":
    main()
