"""cabletest 10 ns, 40 ns and 220 ns on one time axis, original calibration t = (V + 0.51) / 0.02278."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
cal = here
A, B = 0.02278, -0.51  # V/ns, V
sets = [("cabletest_10ns", "cabletest 10 ns", "#2a78d6", -6),
        ("cabletest_40ns.csv", "cabletest 40 ns", "#d6552a", 6),
        ("cabletest_220ns.csv", "cabletest 220 ns", "#2a9d5c", 0)]

fig, ax = plt.subplots(figsize=(18, 7))
for fname, label, color, dx in sets:
    v, n = np.loadtxt(cal / fname, delimiter=",", unpack=True)
    t = (v - B) / A
    ax.step(t, n, where="mid", color=color, lw=1.4, label=f"{label} ({n.sum():.0f} counts)")
    ax.fill_between(t, n, step="mid", color=color, alpha=0.2)
    i = np.flatnonzero(n)
    for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
        c = np.average(t[g], weights=n[g])
        if "220" in label:  # shares positions with the combs: label in a row above, with a guide line
            ax.axvline(c, ymax=0.9, color=color, lw=0.6, ls=":")
            ax.annotate(f"{c:.1f}", (c, 0.9), xycoords=("data", "axes fraction"), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, rotation=90, color=color)
        else:
            ax.annotate(f"{c:.1f}", (c, n[g].max()), xytext=(dx, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, rotation=90, color=color)
ax.set(xlim=(210, 460), ylim=(0, ax.get_ylim()[1] * 1.25), xlabel="Time (ns), t = (V + 0.51) / 0.02278",
       ylabel="Counts per 0.878 ns bin")
ax.set_title("Cable tests, original calibration (peak labels in ns)", pad=28)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(here / "cabletest_overlay_time.png", dpi=180)
