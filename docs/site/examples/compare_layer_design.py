"""Bounded isotropic/anisotropic layer-design study using external SciPy L-BFGS-B."""
import argparse
import csv
import io
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def target(w):
    return np.exp(-((w-1550.)/180.)**8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="Compiled layer_design_compare Rust binary")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--maxiter", type=int, default=25)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    run = str(args.runner.resolve())
    records = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for row, model in enumerate(("isotropic", "anisotropic")):
        for col, n in enumerate((8, 12)):
            ax = axes[row, col]
            inherited = None
            for m in (2, 4, n):
                x0 = np.zeros(m) if inherited is None else np.resize(inherited, m)
                calls = 0
                def objective(x):
                    nonlocal calls
                    calls += 1
                    raw = subprocess.check_output([run, model, str(n), str(m),
                        *[str(float(t)) for t in x]], text=True)
                    values = np.fromstring(raw, sep=" ")
                    assert len(values) == 1+m+14 and np.isfinite(values).all()
                    return values[0], values[1:1+m]
                started = time.perf_counter()
                initial = objective(x0)[0]
                result = minimize(objective, x0, jac=True, method="L-BFGS-B",
                    bounds=[(-6., 6.)]*m, options={"maxiter": args.maxiter,
                        "ftol": 1e-10, "gtol": 1e-6, "maxls": 20})
                # Retain the feasible seed if a bounded local run fails to improve it.
                x = result.x if result.fun <= initial else x0
                final = min(float(result.fun),float(initial))
                duration = time.perf_counter()-started
                inherited = x.copy()
                raw = subprocess.check_output([run,"spectrum",model,str(n),str(m),
                    *[str(float(t)) for t in x]],text=True)
                spectrum = np.genfromtxt(io.StringIO(raw),delimiter=",",names=True)
                stem = f"layer-design-{model}-{n}-{m}"
                (out/(stem+".csv")).write_text(raw)
                dense_error = float(np.mean((spectrum["reflectance"]-target(spectrum["wavelength_nm"]))**2))
                rec = {"model": model, "physical_layers": n, "independent_thicknesses": m,
                    "seed_objective": float(initial), "final_objective": final,
                    "dense_grid_mse": dense_error, "iterations": int(result.nit),
                    "success": bool(result.success), "termination": str(result.message),
                    "objective_gradient_calls_including_seed": calls,
                    "scattering_calls_including_seed": calls*7*n,
                    "optimisation_seconds": duration, "scaled_variables":x.tolist(),
                    "thickness_nm":[float(1550./(4.*(2.1 if i%2==0 else 1.45))+10*x[i%m]) for i in range(n)],
                    "max_cross_transmittance":float(np.max(spectrum["cross_transmittance"]))}
                records.append(rec)
                ax.plot(spectrum["wavelength_nm"],spectrum["reflectance"],label=f"{m} independent")
                print(model,n,m,"MSE",final,"dense",dense_error,"seconds",duration,flush=True)
            wave=np.linspace(1200,1900,141)
            ax.plot(wave,target(wave),"k--",label="Target")
            ax.set(title=f"{model.capitalize()}, {n} physical layers",
                   xlabel="Vacuum wavelength (nm)",ylabel="Unpolarised reflectance",ylim=(-.02,1.02))
            ax.legend(fontsize=8)
    fig.savefig(out/"layer-design-comparison.png",dpi=180)
    data={"optimiser":"SciPy L-BFGS-B","scipy":scipy.__version__,"numpy":np.__version__,
          "platform":platform.platform(),"maxiter_per_stage":args.maxiter,
          "scaled_bounds":[-6,6],"thickness_scale_nm":10,"records":records}
    (out/"layer-design-comparison.json").write_text(json.dumps(data,indent=2)+"\n")
    columns=["model","physical_layers","independent_thicknesses","final_objective",
             "dense_grid_mse","iterations","success","objective_gradient_calls_including_seed",
             "optimisation_seconds"]
    with (out/"layer-design-summary.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=columns,lineterminator="\n");writer.writeheader()
        writer.writerows({k:r[k] for k in columns} for r in records)

if __name__ == "__main__":
    main()
