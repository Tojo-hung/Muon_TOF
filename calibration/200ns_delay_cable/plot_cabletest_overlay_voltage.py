"""cabletest 10 ns, 40 ns and 220 ns on one raw-voltage axis, peaks labelled with centroid voltages."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
cal = here
sets = [("cabletest_10ns.csv", "cabletest 10 ns", "#2a78d6", -6),
        ("cabletest_40ns.csv", "cabletest 40 ns", "#d6552a", 6),
        ("cabletest_220ns.csv", "cabletest 220 ns", "#2a9d5c", 0)]

fig, ax = plt.subplots(figsize=(18, 7))
for fname, label, color, dx in sets:
    v, n = np.loadtxt(cal / fname, delimiter=",", unpack=True)
    ax.step(v, n, where="mid", color=color, lw=1.4, label=f"{label} ({n.sum():.0f} counts)")
    ax.fill_between(v, n, step="mid", color=color, alpha=0.2)
    i = np.flatnonzero(n)
    for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
        c = np.average(v[g], weights=n[g])
        if "220" in label:  # shares positions with the combs, so label in a row above them with a guide line
            ax.axvline(c, ymax=0.9, color=color, lw=0.6, ls=":")
            ax.annotate(f"{c:.3f}", (c, 0.9), xycoords=("data", "axes fraction"), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, rotation=90, color=color)
        else:
            ax.annotate(f"{c:.3f}", (c, n[g].max()), xytext=(dx, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, rotation=90, color=color)
ax.set(xlim=(4.3, 9.9), ylim=(0, ax.get_ylim()[1] * 1.25), xlabel="MCA input voltage (V)",
       ylabel="Counts per 0.02 V bin", title="Cable tests, raw voltage (peak labels in V)", )
ax.set_title("Cable tests, raw voltage (peak labels in V)", pad=28)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(here / "plots" / "cabletest_overlay_voltage.png", dpi=180)
