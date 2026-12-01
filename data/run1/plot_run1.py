from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
v, n = np.loadtxt(here / "Run1_1m_30-11-2026.csv", delimiter=",", unpack=True)
w = v[1] - v[0]

fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
for ax, scale in zip(axes, ("linear", "log")):
    ax.stairs(n, np.append(v - w / 2, v[-1] + w / 2), fill=True, color="#2a78d6")
    ax.set_yscale(scale)
    ax.set_ylabel(f"Counts per {w:.2f} V bin" + (" (log)" if scale == "log" else ""))
    ax.grid(axis="y", color="#e5e5e2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].set_ylim(bottom=0.7)
axes[1].set_xlim(0, 10)
axes[1].set_xlabel("MCA input voltage (V)")
axes[0].set_title("Run 1, 1 m, 30-11-2026: MCA spectrum")
fig.tight_layout()
fig.savefig(here / "Run1_spectrum.png", dpi=180)

print("bins", len(n), "total", n.sum())
for lo, hi in [(0, 1), (1, 4), (4, 5), (5, 10)]:
    m = (v >= lo) & (v < hi)
    print(f"{lo}-{hi} V: counts {n[m].sum():.0f}, max {n[m].max():.0f} at {v[m][n[m].argmax()]:.2f} V")
m = (v > 4) & (v < 5)
x, y = v[m], n[m]
above = x[y >= y.max() / 2]
mu = (x * y).sum() / y.sum()
print("mean", mu, "rms", np.sqrt((y * (x - mu) ** 2).sum() / y.sum()), "half-max span", above.min(), above.max())
