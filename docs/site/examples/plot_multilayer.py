"""Plot the CSV emitted by the Rust multilayer example."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path)
parser.add_argument("--output", type=Path, default=Path("multilayer.png"))
args = parser.parse_args()
d = np.genfromtxt(args.csv, delimiter=",", names=True)
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.plot(d["wavelength_nm"], d["reflectance"], label="Reflectance")
ax.plot(d["wavelength_nm"], d["transmittance"], label="Transmittance")
ax.set(xlabel="Vacuum wavelength (nm)", ylabel="Incident power fraction",
       title="Four-period dielectric mirror, normal incidence", ylim=(-.02, 1.02))
ax.legend()
fig.savefig(args.output, dpi=180)
