"""cabletest_10ns and cabletest_40ns on the raw MCA voltage axis, one plot each, peaks labelled."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
for fname, label, color in [("cabletest_10ns.csv", "10 ns", "#2a78d6"), ("cabletest_40ns.csv", "40 ns", "#d6552a")]:
    v, n = np.loadtxt(here / fname, delimiter=",", unpack=True)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(v, n, width=0.02, color=color)
    i = np.flatnonzero(n)
    cs = []
    for g in np.split(i, np.flatnonzero(np.diff(i) > 2) + 1):
        c = np.average(v[g], weights=n[g])
        cs.append(c)
        ax.annotate(f"{c:.3f} V", (c, n[g].max()), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set(xlim=(4, 10), ylim=(0, n.max() * 1.3), xlabel="MCA input voltage (V)",
           ylabel="Counts per 0.02 V bin", title=f"cabletest {label}, raw voltage ({n.sum():.0f} counts, {len(cs)} peaks)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / "plots" / f"cabletest_{label.split()[0]}ns_voltage.png", dpi=180)
    plt.close(fig)
    print(label, np.round(np.diff(cs).mean(), 4), "V mean spacing")
