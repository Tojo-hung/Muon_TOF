"""10 ns and 40 ns calibration data, one plot each, on the fitted no-cable calibration (calibration/tof_calibration.py)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tof_calibration import t_no_cable, BIN_NS_NO_CABLE
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
for fname, label, color in [("p001_r008_10s", "10 ns", "#2a78d6"), ("p004_r008_10s", "40 ns", "#d6552a")]:
    v, n = np.loadtxt(here / f"{fname}.csv", delimiter=",", unpack=True)
    t = t_no_cable(v)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(t, n, width=BIN_NS_NO_CABLE, color=color)
    i = np.flatnonzero(n)
    for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
        c = np.average(t[g], weights=n[g])
        ax.annotate(f"{c:.1f} ns", (c, n[g].max()), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(0, 100), ylim=(0, n.max() * 1.2), xlabel="Time (ns), no-cable calibration",
           ylabel=f"Counts per {BIN_NS_NO_CABLE:.3f} ns bin", title=f"{label} calibrator period ({n.sum():.0f} counts)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / "plots" / f"calibration_{label.split()[0]}ns_time.png", dpi=180)
    plt.close(fig)
