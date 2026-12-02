"""10 ns and 40 ns calibration data, one plot each, on the raw MCA voltage axis."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
for fname, label, color in [("p001_r008_10s", "10 ns", "#2a78d6"), ("p004_r008_10s", "40 ns", "#d6552a")]:
    v, n = np.loadtxt(here / f"{fname}.csv", delimiter=",", unpack=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(v, n, width=0.02, color=color)
    i = np.flatnonzero(n)
    for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
        c = np.average(v[g], weights=n[g])
        ax.annotate(f"{c:.3f} V", (c, n[g].max()), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(0, 2.5), ylim=(0, n.max() * 1.2), xlabel="MCA input voltage (V)",
           ylabel="Counts per 0.02 V bin", title=f"{label} calibrator period, raw voltage ({n.sum():.0f} counts)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / "plots" / f"calibration_{label.split()[0]}ns_voltage.png", dpi=180)
    plt.close(fig)
