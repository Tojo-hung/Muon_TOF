"""220 ns cable test timing data, converted with the original first-guess calibration
(0.02278 V/ns slope, -0.51 V offset: t = (V + 0.51) / 0.02278)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
A, B = 0.02278, -0.51  # V/ns, V
v, n = np.loadtxt(here / "cabletest_220ns.csv", delimiter=",", unpack=True)
t = (v - B) / A

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(t, n, width=0.02 / A, color="#2a78d6")
ax.set(xlim=(0, (10 - B) / A), ylim=(0, n.max() * 1.3), xlabel="Time (ns), t = (V + 0.51) / 0.02278",
       ylabel=f"Counts per {0.02 / A:.3f} ns bin",
       title=f"220 ns cable test, original calibration ({n.sum():.0f} counts)")
i = np.flatnonzero(n)
for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
    c = np.average(t[g], weights=n[g])
    ax.annotate(f"{c:.1f} ns", (c, n[g].max()), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, rotation=90)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(here / "cabletest_220ns_time.png", dpi=180)
print(f"peaks span {t[n > 0].min():.1f}-{t[n > 0].max():.1f} ns")
