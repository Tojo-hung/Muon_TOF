"""cabletest 10 ns, 40 ns and 220 ns (20 ns period) on one time axis, cable-in calibration (time minus cable delay).
Note: cabletest_40ns.csv also contains the 10 ns run (MCA not cleared)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tof_calibration import t_minus_cable, BIN_NS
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
    t = t_minus_cable(v)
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
ax.set(xlim=(0, 255), ylim=(0, ax.get_ylim()[1] * 1.25), xlabel="Time minus delay cable (ns)",
       ylabel=f"Counts per {BIN_NS:.3f} ns bin")
ax.set_title("Cable tests, cable-in calibration (peak labels in ns)", pad=28)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(here / "plots" / "cabletest_overlay_time.png", dpi=180)
