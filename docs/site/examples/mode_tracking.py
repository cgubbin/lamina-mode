"""Track two planar guides through changing localisation, then characterise their modes."""
import argparse
import json
import math
from pathlib import Path
import lamina
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def stack(d):
    return lamina.Stack(1., [lamina.Layer.from_index(2.2,350e-9),
        lamina.Layer.from_index(1.,250e-9), lamina.Layer.from_index(2.2,float(d))],1.)


def solve(d, wavelength=1.55e-6):
    return lamina.enumerate_guided_modes(stack(d),
        lamina.GuidedRequest(wavelength,family="TE"),strict=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("results"))
    out=parser.parse_args().output_dir
    out.mkdir(parents=True,exist_ok=True)
    ds=np.linspace(220e-9,480e-9,21)
    sweep=lamina.track_guided_modes([stack(x) for x in ds],
        lamina.GuidedRequest(1.55e-6,family="TE"),
        parameter=lamina.Parameter.thickness(2),values=ds)
    assert all(b.is_complete for b in sweep.bases)
    assert all(m.lost_at is None for m in sweep.modes[:2])
    assert any(m.born > 0 for m in sweep.modes)
    rows=[]
    for k,b in enumerate(sweep.bases):
        samples=[]
        for ident in sweep.modes:
            i=ident.indices[k]
            if i is None:
                samples.append(None)
                continue
            fractions=b.power_fractions(i)
            assert abs(fractions.sum()-1)<1e-8
            ng=b.group_index(i)
            samples.append({"basis_index":i,"n_eff":float(b.n_eff[i].real),
                "regional_power_fraction":fractions.tolist(),"group_index":ng.value,
                "group_energy_estimate":ng.energy_estimate,
                "group_relative_discrepancy":ng.relative_discrepancy,
                "dneff_per_nm":float(b.n_eff_sensitivity(i,lamina.Parameter.thickness(2)).real*1e-9)})
        rows.append({"thickness_m":float(ds[k]),"modes":samples})
    b=sweep.bases[10]
    z=np.linspace(-.8e-6,1.75e-6,501)
    sensitivity=b.sensitivity(0,lamina.Parameter.thickness(2),z)
    assert all(x is None for x in sensitivity.sample_failures)
    assert abs(sum(sensitivity.power_fraction_rates)) < 1e-6
    # Independent finite differences at the centre, away from exact interfaces.
    hd=1e-11
    plus,minus=solve(ds[10]+hd),solve(ds[10]-hd)
    analytic=b.n_eff_sensitivity(0,lamina.Parameter.thickness(2)).real
    fd=(plus.n_eff[0].real-minus.n_eff[0].real)/(2*hd)
    assert abs(fd-analytic)/abs(analytic)<1e-5
    power_fd=(plus.power_fractions(0)-minus.power_fractions(0))/(2*hd)
    power_error=float(np.max(abs(power_fd-sensitivity.power_fraction_rates))/max(abs(power_fd)))
    assert power_error<1e-5
    # Fixed-lab samples stay away from moving interfaces.
    offsets=np.linspace(.05,.95,51)
    zp=600e-9+offsets*ds[10]
    zm=zp.copy()
    zc=600e-9+offsets*ds[10]
    rate=b.sensitivity(0,lamina.Parameter.thickness(2),zc,frame="fixed_lab")
    ep,_=plus.field_arrays(zp,modes=[0])
    em,_=minus.field_arrays(zm,modes=[0])
    efd=(ep[0]-em[0])/(2*hd)
    # Gauge is the same fixed interface phase in the three solves.
    field_error=float(np.max(abs(efd-rate.d_electric_v_per_m))/np.max(abs(efd)))
    assert field_error<1e-4
    hw=1e-11
    ng_fd=b.n_eff[0].real-1.55e-6*(solve(ds[10],1.55e-6+hw).n_eff[0].real-
                                  solve(ds[10],1.55e-6-hw).n_eff[0].real)/(2*hw)
    assert abs(ng_fd-b.group_index(0).value)<1e-6
    # The highest-index branch changes localisation across the thickness sweep.
    first,last=rows[0]["modes"][0],rows[-1]["modes"][0]
    assert first["regional_power_fraction"][1] > first["regional_power_fraction"][3]
    assert last["regional_power_fraction"][1] < last["regional_power_fraction"][3]
    fig,ax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    colors=["#006c67","#b35e31","#6673a0"]
    for j,ident in enumerate(sweep.modes):
        ax[0,0].plot(ds*1e9,sweep.n_eff[j].real,color=colors[j],label=f"Branch {j}")
        ax[1,0].plot(ds*1e9,[r["modes"][j]["group_index"] if r["modes"][j] else np.nan for r in rows],
                     color=colors[j],label=f"Branch {j}")
    for j,label in ((1,"First guide"),(3,"Second guide")):
        ax[0,1].plot(ds*1e9,[r["modes"][0]["regional_power_fraction"][j] for r in rows],label=label)
    for k in (0,10,20):
        bb=sweep.bases[k]
        e,_=bb.field_arrays(z,modes=[sweep.modes[0].indices[k]])
        ey=abs(e[0,:,1]);ax[1,1].plot(z*1e6,ey/max(ey),label=f"d2 = {ds[k]*1e9:.0f} nm")
    ax[0,0].set(xlabel="Second-guide thickness (nm)",ylabel="Effective index",title="Tracked branches and a mode entering at cutoff")
    ax[0,1].set(xlabel="Second-guide thickness (nm)",ylabel="Fraction of total power",title="Highest-index branch: localisation exchange")
    ax[1,0].set(xlabel="Second-guide thickness (nm)",ylabel="Group index",title="Dispersion checked against energy velocity")
    ax[1,1].axvspan(0,.35,color="gray",alpha=.12)
    ax[1,1].axvline(.6,color="gray",alpha=.4,linestyle=":")
    ax[1,1].set(xlabel="Normal position z (µm)",ylabel="Relative |Ey|",title="One tracked branch, changing field shape")
    for a in ax.flat:a.legend(fontsize=8)
    fig.savefig(out/"mode-tracking.png",dpi=180)
    data={"wavelength_m":1.55e-6,"first_guide_thickness_m":350e-9,"gap_m":250e-9,
        "guide_index":2.2,"identities":[{"label":m.label,"born":m.born,"indices":m.indices,
             "lost_at":m.lost_at,"cause":m.cause} for m in sweep.modes],"rows":rows,
        "checks":{"dneff_relative_fd_error":float(abs(fd-analytic)/abs(analytic)),
                  "power_fraction_rate_relative_fd_error":power_error,
                  "fixed_lab_E_rate_relative_fd_error":field_error,
                  "group_index_fd":float(ng_fd)}}
    (out/"mode-tracking.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Tracked",len(sweep.modes),"identities; field/power/group/sensitivity checks:",data["checks"])

if __name__=="__main__":main()
