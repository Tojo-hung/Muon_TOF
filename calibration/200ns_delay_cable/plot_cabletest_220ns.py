"""cabletest_220ns (20 ns period + 200 ns cable) on the cable-in calibration: time minus the cable delay.
The peaks should sit at k x 20 ns."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tof_calibration import t_minus_cable, BIN_NS
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
v, n = np.loadtxt(here / "cabletest_220ns.csv", delimiter=",", unpack=True)
t = t_minus_cable(v)

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(t, n, width=BIN_NS, color="#2a78d6")
ax.set(xlim=(0, float(t_minus_cable(10))), ylim=(0, n.max() * 1.3), xlabel="Time minus delay cable (ns)",
       ylabel=f"Counts per {BIN_NS:.3f} ns bin",
       title=f"Cable test, 20 ns period, cable-in calibration ({n.sum():.0f} counts)")
i = np.flatnonzero(n)
for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
    c = np.average(t[g], weights=n[g])
    ax.annotate(f"{c:.1f} ns", (c, n[g].max()), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, rotation=90)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(here / "plots" / "cabletest_220ns_time.png", dpi=180)
print(f"peaks span {t[n > 0].min():.1f}-{t[n > 0].max():.1f} ns")
