"""Time calibration of the TAC + MCA chain with an ORTEC 462 time calibrator.
File names give period and range in units of 0.01 us: p008_r256 = 0.08 us, 2.56 us."""
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
out = here / "plots"
out.mkdir(exist_ok=True)
BIN_V = 0.02
# first guess, used only to label each peak with its multiple k of the period
GUESS_A, GUESS_B = 0.02278, -0.51  # V/ns, V


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


points = []  # (file, period_ns, k, time_ns, centroid_V, counts)
for f in sorted(here.glob("p*_r*.csv")):
    P, R = (int(s) * 10 for s in re.match(r"p(\d+)_r(\d+)", f.stem).groups())  # ns
    v, n = np.loadtxt(f, delimiter=",", unpack=True)
    idx = np.flatnonzero(n)
    # neighbouring non-empty bins (gap of at most one empty bin) form one peak
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)
    peaks = []
    for g in groups:
        c = np.average(v[g], weights=n[g])
        k = int(round((c - GUESS_B) / GUESS_A / P))
        peaks.append((c, k, n[g].sum()))
        points.append((f.stem, P, k, k * P, c, n[g].sum()))
    assert len({k for _, k, _ in peaks}) == len(peaks), f"duplicate peak label in {f.name}"

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(v, n, width=BIN_V, color="#2a78d6")
    ax.set(xlim=(0, 10), ylim=(0, n.max() * 1.25), xlabel="MCA input voltage (V)",
           ylabel="Counts per 0.02 V bin",
           title=f"{f.stem}: period {P / 1000:.2f} us, range {R / 1000:.2f} us, "
                 f"{n.sum():.0f} counts, {len(peaks)} peaks")
    if len(peaks) <= 10:
        for c, k, _ in peaks:
            top = n[(v > c - 0.05) & (v < c + 0.05)].max()
            ax.annotate(f"{c:.3f} V\n{k * P} ns", (c, top), ha="center", va="bottom", fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / f"{f.stem}.png", dpi=160)
    plt.close(fig)

t = np.array([p[3] for p in points], float)
V = np.array([p[4] for p in points])
LINEAR_MAX_NS = 360  # response bends above this
lin = t <= LINEAR_MAX_NS
(a, b), cov = np.polyfit(t[lin], V[lin], 1, cov=True)
res = V - (a * t + b)
ea, eb = np.sqrt(np.diag(cov))

fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
top.plot(t[lin], V[lin], "o", ms=4, color="#2a78d6", label="peaks used in fit (up to 360 ns)")
top.plot(t[~lin], V[~lin], "o", ms=4, mfc="none", color="#2a78d6", label="peaks above 360 ns, not fitted")
x = np.array([0, t.max() * 1.03])
top.plot(x, a * x + b, color="#52514e", lw=1, label="linear fit")
top.set(ylabel="Peak centroid (V)",
        title=f"V = ({a * 1000:.4f} ± {ea * 1000:.4f}) mV/ns × t + ({b:.4f} ± {eb:.4f}) V\n"
              f"one 0.02 V bin = {BIN_V / a:.4f} ns")
top.legend(frameon=False)
bot.axhline(0, color="#999994", lw=0.8)
bot.axhspan(-BIN_V / 2 / a, BIN_V / 2 / a, color="#2a78d6", alpha=0.1)
bot.plot(t[lin], res[lin] / a, "o", ms=4, color="#2a78d6")
bot.plot(t[~lin], res[~lin] / a, "o", ms=4, mfc="none", color="#2a78d6")
bot.set(xlabel="Calibrator time k × period (ns)", ylabel="Residual (ns)")
style(top)
style(bot)
fig.tight_layout()
fig.savefig(out / "calibration_fit.png", dpi=160)

with open(here / "calibration_peaks.csv", "w") as fh:
    fh.write("file,period_ns,k,time_ns,centroid_V,counts,residual_ns\n")
    for p, r in zip(points, res):
        fh.write(f"{p[0]},{p[1]},{p[2]},{p[3]},{p[4]:.4f},{p[5]:.0f},{r / a:.3f}\n")

for name in sorted({p[0] for p in points}):
    s = [p for p in points if p[0] == name]
    if len(s) > 1:
        slope = np.polyfit([p[3] for p in s], [p[4] for p in s], 1)[0]
        print(f"{name}: {len(s)} peaks, k {s[0][2]}-{s[-1][2]}, slope {slope * 1000:.3f} mV/ns")
    else:
        print(f"{name}: 1 peak, k {s[0][2]}")
print(f"slope {a * 1000:.4f} +/- {ea * 1000:.4f} mV/ns, offset {b:.4f} +/- {eb:.4f} V")
print(f"ns per V {1 / a:.3f}; bin {BIN_V / a:.4f} ns; t(0 V) {-b / a:.2f}; t(10 V) {(10 - b) / a:.1f}")
print(f"fitted {lin.sum()} of {len(t)} peaks; rms res {np.std(res[lin]) / a:.3f} ns, max {np.abs(res[lin]).max() / a:.3f} ns; "
      f"max above {LINEAR_MAX_NS} ns {np.abs(res[~lin]).max() / a:.2f} ns")
print(f"Run1 peak 4.474 V -> {(4.474 - b) / a:.1f} ns, sigma 0.080 V -> {0.080 / a:.2f} ns")
