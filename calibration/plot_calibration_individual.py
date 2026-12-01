"""10 ns and 40 ns calibration data, one plot each, original calibration t = (V + 0.51) / 0.02278."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
A, B = 0.02278, -0.51  # V/ns, V
for fname, label, color in [("p001_r008_10s", "10 ns", "#2a78d6"), ("p004_r008_10s", "40 ns", "#d6552a")]:
    v, n = np.loadtxt(here / f"{fname}.csv", delimiter=",", unpack=True)
    t = (v - B) / A
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(t, n, width=0.02 / A, color=color)
    i = np.flatnonzero(n)
    for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
        c = np.average(t[g], weights=n[g])
        ax.annotate(f"{c:.1f} ns", (c, n[g].max()), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(0, 100), ylim=(0, n.max() * 1.2), xlabel="Time (ns), t = (V + 0.51) / 0.02278",
           ylabel="Counts per 0.878 ns bin", title=f"{label} calibrator period, original calibration ({n.sum():.0f} counts)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / f"calibration_{label.split()[0]}ns_time.png", dpi=180)
    plt.close(fig)
