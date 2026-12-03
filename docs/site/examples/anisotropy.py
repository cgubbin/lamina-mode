"""Rotated uniaxial slab: hybrid modes, tensor controls and six-component fields."""
import argparse
import json
import math
from pathlib import Path
import lamina
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def solve(phi, extraordinary=2.3):
    material = lamina.Uniaxial(1.8**2, extraordinary**2,
                              optic_axis=(math.pi/3, float(phi)))
    stack = lamina.Stack(1., [lamina.Layer(material, 500e-9)], 1.)
    return lamina.enumerate_guided_modes(stack,
        lamina.GuidedRequest(1.55e-6, family="all"), strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    angles = np.linspace(0, math.pi/2, 13)
    rows = []
    for phi in angles:
        basis = solve(phi)
        assert np.max(np.abs(basis.n_eff.imag)) < 1e-8
        rows.append({"phi_rad": float(phi), "n_eff": basis.n_eff.real.tolist(),
                     "labels": basis.labels})
    assert set(rows[0]["labels"]) <= {"TE", "TM"}
    assert all(x == "hybrid" for x in rows[5]["labels"])
    # Isotropy removes the rotation dependence and reproduces separate TE/TM ladders.
    iso0, iso1 = solve(0, 1.8), solve(.63, 1.8)
    assert np.max(np.abs(iso0.n_eff-iso1.n_eff)) < 1e-9
    stack = lamina.Stack(1., [lamina.Layer.from_index(1.8, 500e-9)], 1.)
    separate = sorted([float(x.real) for family in ("TE", "TM")
        for x in lamina.enumerate_guided_modes(stack,
            lamina.GuidedRequest(1.55e-6, family=family), strict=True).n_eff], reverse=True)
    assert np.max(np.abs(iso0.n_eff.real-separate)) < 1e-9
    basis = solve(angles[5])
    z = np.linspace(-500e-9, 1000e-9, 601)
    e, h = basis.field_arrays(z)
    assert np.isfinite(e).all() and np.isfinite(h).all()
    # Interface conditions: tangential E/H and normal D/B, using one-sided sampling.
    boundaries = np.array([0., 500e-9])
    ep, hp = basis.field_arrays(boundaries, side="+z")
    em, hm = basis.field_arrays(boundaries, side="-z")
    te = np.max(abs(ep[:,:,:2]-em[:,:,:2]))/np.max(abs(e))
    th = np.max(abs(hp[:,:,:2]-hm[:,:,:2]))/np.max(abs(h))
    assert max(te, th) < 1e-7
    rotation = lamina.Rotation.from_optic_axis(math.pi/3, float(angles[5])).as_array()
    tensor = rotation @ np.diag([1.8**2,1.8**2,2.3**2]) @ rotation.T
    dp, dm = ep.copy(), em.copy()
    dp[:,0,:] = ep[:,0,:] @ tensor.T
    dm[:,1,:] = em[:,1,:] @ tensor.T
    normal_d = np.max(abs(dp[:,:,2]-dm[:,:,2]))/max(np.max(abs(dp)),np.max(abs(dm)))
    normal_b = np.max(abs(hp[:,:,2]-hm[:,:,2]))/np.max(abs(h))
    assert max(normal_d, normal_b) < 1e-7
    power = basis.field_integrals(0, forms=("power_flux",)).values.sum().real
    assert abs(power-1) < 1e-8
    fractions = np.sum(abs(e[0])**2, axis=0)
    fractions /= fractions.sum()
    assert min(fractions) > 1e-5
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    # Indices here are descending neff at each angle, not claimed global branch identities.
    for j in range(max(len(x["n_eff"]) for x in rows)):
        ax[0].plot(angles*180/math.pi,
            [x["n_eff"][j] if j < len(x["n_eff"]) else np.nan for x in rows], "o-")
    ax[0].set(xlabel="Optic-axis azimuth phi (degrees)", ylabel="Effective index",
              title="Tilt theta = 60 degrees")
    for j, label in enumerate(("Ex", "Ey", "Ez")):
        ax[1].plot(z*1e6, abs(e[0,:,j])/np.max(abs(e[0])), label=label)
    for j, label in enumerate(("Hx", "Hy", "Hz")):
        ax[2].plot(z*1e6, abs(h[0,:,j])/np.max(abs(h[0])), label=label)
    for a, title in zip(ax[1:], ("Hybrid mode: electric components", "Hybrid mode: magnetic components")):
        a.axvspan(0, .5, alpha=.12, color="C0")
        a.set(xlabel="Normal position z (µm)", ylabel="Relative component magnitude", title=title)
        a.legend()
    fig.savefig(out/"anisotropy.png", dpi=180)
    data = {"wavelength_m": 1.55e-6, "thickness_m": 500e-9,
        "ordinary_index": 1.8, "extraordinary_index": 2.3,
        "theta_rad": math.pi/3, "sweep": rows,
        "field_phi_rad": float(angles[5]), "electric_component_fractions": fractions.tolist(),
        "relative_tangential_E_defect": float(te), "relative_tangential_H_defect": float(th),
        "relative_normal_D_defect": float(normal_d), "relative_normal_B_defect": float(normal_b),
        "longitudinal_power_w_per_m": float(power),
        "isotropic_rotation_neff_defect": float(np.max(abs(iso0.n_eff-iso1.n_eff)))}
    (out/"anisotropy.json").write_text(json.dumps(data, indent=2)+"\n")
    print("Hybrid anisotropy checks passed; interface defects:", te, th)

if __name__ == "__main__":
    main()
