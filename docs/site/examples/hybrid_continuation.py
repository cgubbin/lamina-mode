"""Hybrid spectral continuation with counted stations and explicit stop evidence."""
import argparse,json,math
from pathlib import Path
import lamina
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("results"))
    out=parser.parse_args().output_dir;out.mkdir(parents=True,exist_ok=True)
    material=lamina.Uniaxial(1.8**2,2.3**2,optic_axis=(math.pi/3,.4))
    stack=lamina.Stack(1.,[lamina.Layer(material,500e-9)],1.)
    wavelengths=np.linspace(1.55e-6,1.6e-6,6)
    request=lamina.GuidedRequest(float(wavelengths[0]),family="all")
    sweep=lamina.sweep_wavelength(stack,request,wavelengths)
    assert all(b.is_complete for b in sweep.bases)
    assert all(label=="hybrid" for label in sweep.bases[0].labels)
    # Continue only the seeded mode. Stations strictly leave the seed wavelength.
    continuation=sweep.bases[0].continue_mode(0,wavelengths[1:],radius=100.)
    assert continuation.stop_kind is None
    assert np.max(abs(continuation.n_eff-sweep.n_eff[0,1:]))<1e-8
    assert all(m.lost_at is None for m in sweep.modes)
    fig,ax=plt.subplots(figsize=(7,3.5),constrained_layout=True)
    for i in range(len(sweep.modes)):
        ax.plot(wavelengths*1e9,sweep.n_eff[i].real,"o-",label=f"Hybrid branch {i}")
    ax.plot(wavelengths[1:]*1e9,continuation.n_eff.real,"x",color="black",label="Seed-only continuation")
    ax.set(xlabel="Vacuum wavelength (nm)",ylabel="Effective index",title="Hybrid modes: counted sweep and individual continuation")
    ax.legend(fontsize=8);fig.savefig(out/"hybrid-continuation.png",dpi=180)
    data={"wavelength_m":wavelengths.tolist(),"n_eff":sweep.n_eff.real.tolist(),
          "expected":[b.expected for b in sweep.bases],"found":[b.found for b in sweep.bases],
          "continuation_stop_kind":continuation.stop_kind,"radii":continuation.radii,
          "shrinks":continuation.shrinks,"stop_cause":continuation.stop_cause}
    (out/"hybrid-continuation.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Hybrid counted sweep agrees with seed continuation; stop:",continuation.stop_kind)

if __name__=="__main__":main()
