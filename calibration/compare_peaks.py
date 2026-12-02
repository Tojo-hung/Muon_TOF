"""How much do the Run 1 and Run 2 timing peaks move with the choice of calibration?

Each run's peak is fitted ONCE in volts (Gaussian + constant; Run 1 window 4.20-4.75 V as in data/run1/fit_run1.py,
Run 2 window +/-15 ns around the maximum as in data/run2/plot_run2_time.py). The two voltages are then converted to
"start-stop interval minus the delay cable" with each calibration method below.

Inputs : calibration_constants.json (through tof_calibration.py), 200ns_delay_cable/delay_cable_results.txt numbers
         for methods B and F, data/run1 and data/run2 spectra.
Outputs: method_comparison.csv, method_comparison.txt, plots/method_comparison.png
Run    : python3 calibration/compare_peaks.py
"""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(here))
import tof_calibration as tc  # noqa: E402

out = here / "plots"
out.mkdir(exist_ok=True)
C_CM_NS = 29.9792458
SEP = {"Run 1": 100.0, "Run 2": 136.0}  # paddle separation (cm)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# ------------------------------------------------------------------ peak fits (volts)
g = lambda x, A, mu, s, C: A * np.exp(-0.5 * ((x - mu) / s) ** 2) + C
peaks = {}
for lab, f, win in [("Run 1", root / "data/run1/Run1_1m_30-11-2026.csv", (4.20, 4.75)),
                    ("Run 2", root / "data/run2/run2_1-36m_dec1.csv", None)]:
    v, n = np.loadtxt(f, delimiter=",", unpack=True)
    w = (v > win[0]) & (v < win[1]) if win else np.abs(v - v[n.argmax()]) < 15 * tc.A_CABLE
    p, c = curve_fit(g, v[w], n[w], p0=[n[w].max(), v[w][n[w].argmax()], 0.08, 10],
                     sigma=np.sqrt(np.maximum(n[w], 1)), absolute_sigma=True)
    chi = np.sum(((n[w] - g(v[w], *p)) / np.sqrt(np.maximum(n[w], 1))) ** 2) / (w.sum() - 4)
    peaks[lab] = dict(V=p[1], sV=np.sqrt(c[1, 1] * max(chi, 1)), sig=abs(p[2]), chi=chi)

# ------------------------------------------------------------------ calibration methods
D = tc.D_NS
# (key, short label, family, V -> t - D, slope a in V/ns used for the peak error)
METHODS = [
    ("A", "Cable-in, first peaks kP <= 60 ns (recommended)", "cable-in",
     tc.t_minus_cable, tc.A_CABLE),
    ("B", "Cable-in, all comb peaks <= 360 ns", "cable-in",
     lambda V: (V - 4.2340) / 0.022471, 0.022471),
    ("C", "Cable-only, D assumed 200 ns, minus 200", "cable-in",
     lambda V: (V + 0.2945) / 0.022610 - 200, 0.022610),
    ("D", "Nearest comb peak (10 ns, k = 1, 4.4546 V)", "cable-in",
     lambda V: 10 + (V - 4.4546) / 0.022610, 0.022610),
    ("E", "No-cable calibration minus measured D", "no-cable",
     lambda V: tc.t_no_cable(V) - D, tc.A_NO_CABLE),
    ("F", "Global fit (a, b, D together)", "no-cable",
     lambda V: (V + 0.5100) / 0.0227792 - D, 0.0227792),
    ("G", "No-cable calibration minus nominal 200 ns (old)", "old",
     lambda V: tc.t_no_cable(V) - 200, tc.A_NO_CABLE),
]

say("PEAK FITS (Gaussian + constant, in volts)")
for lab, pk in peaks.items():
    say(f"  {lab}: V = {pk['V']:.4f} +/- {pk['sV']:.4f} V, sigma = {pk['sig']:.4f} V "
        f"({pk['sig'] / tc.A_CABLE:.2f} ns), chi2/ndf = {pk['chi']:.1f}")
say()

rows = []
for key, name, fam, f, a in METHODS:
    t1, t2 = (float(f(peaks[r]["V"])) for r in ("Run 1", "Run 2"))
    e1, e2 = (peaks[r]["sV"] / a for r in ("Run 1", "Run 2"))
    rows.append(dict(key=key, name=name, family=fam, t1=t1, t2=t2, e1=e1, e2=e2, d=t2 - t1,
                     ed=np.hypot(e1, e2)))
ref = rows[0]
say(f"{'':3}{'method':50s} {'Run 1':>7} {'Run 2':>7} {'R2-R1':>7} {'dRun1':>7} {'dRun2':>7}   (ns)")
for r in rows:
    say(f"{r['key']:3}{r['name']:50s} {r['t1']:7.2f} {r['t2']:7.2f} {r['d']:7.2f} "
        f"{r['t1'] - ref['t1']:+7.2f} {r['t2'] - ref['t2']:+7.2f}")

valid = [r for r in rows if r["family"] != "old"]
cab = [r for r in rows if r["family"] == "cable-in"]
noc = [r for r in rows if r["family"] == "no-cable"]
spread = lambda rs, k: max(x[k] for x in rs) - min(x[k] for x in rs)
say()
say("SPREADS (ns)")
say(f"  cable-in methods A-D : Run 1 {spread(cab, 't1'):.2f}, Run 2 {spread(cab, 't2'):.2f}, R2-R1 {spread(cab, 'd'):.2f}")
say(f"  no-cable methods E-F : Run 1 {spread(noc, 't1'):.2f}, Run 2 {spread(noc, 't2'):.2f}, R2-R1 {spread(noc, 'd'):.2f}")
say(f"  all valid A-F        : Run 1 {spread(valid, 't1'):.2f}, Run 2 {spread(valid, 't2'):.2f}, R2-R1 {spread(valid, 'd'):.2f}")
say(f"  old method G vs A    : Run 1 {rows[-1]['t1'] - ref['t1']:+.2f}, Run 2 {rows[-1]['t2'] - ref['t2']:+.2f}")
say(f"  peak-position stat error (A, incl. calibration): Run 1 "
    f"{float(tc.t_minus_cable_err(peaks['Run 1']['V'], peaks['Run 1']['sV'])):.2f}, Run 2 "
    f"{float(tc.t_minus_cable_err(peaks['Run 2']['V'], peaks['Run 2']['sV'])):.2f}; method syst {tc.CABLE_METHOD_SYST_NS:.2f}")
tof = {k: s / C_CM_NS for k, s in SEP.items()}
say()
say("EXPECTATION")
say(f"  light-speed flight times: Run 1 {tof['Run 1']:.2f} ns, Run 2 {tof['Run 2']:.2f} ns -> "
    f"Run 2 - Run 1 >= {tof['Run 2'] - tof['Run 1']:.2f} ns (slower muons make it larger)")
say(f"  measured Run 2 - Run 1 = {ref['d']:.2f} +/- {ref['ed']:.2f} ns: wrong sign, "
    f"{(tof['Run 2'] - tof['Run 1']) - ref['d']:.1f} ns from the minimum expected")

with open(here / "method_comparison.csv", "w") as fh:
    fh.write("key,method,family,run1_ns,run1_err_ns,run2_ns,run2_err_ns,run2_minus_run1_ns\n")
    for r in rows:
        fh.write(f"{r['key']},\"{r['name']}\",{r['family']},{r['t1']:.3f},{r['e1']:.3f},"
                 f"{r['t2']:.3f},{r['e2']:.3f},{r['d']:.3f}\n")
(here / "method_comparison.txt").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ figure
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#d6552a", "#2b2b29", "#6f6e69", "#e5e5e2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]}, sharey=True)
y = np.arange(len(rows))[::-1]
labels = [f"{r['key']}  {r['name']}" for r in rows]

# left: absolute peak times, valid methods (G is off-scale: arrow + value)
XL = (5.0, 13.0)
for yi, r in zip(y, rows):
    if max(r["t1"], r["t2"]) > XL[1]:  # off-scale (old method): print the values instead
        ax1.annotate(f"off scale: Run 1 {r['t1']:.1f} ns, Run 2 {r['t2']:.1f} ns  →", (XL[1], yi), xytext=(-4, 0),
                     textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)
        continue
    for t, e, col, mk in ((r["t1"], r["e1"], BLUE, "o"), (r["t2"], r["e2"], ORANGE, "s")):
        ax1.errorbar(t, yi, xerr=e, fmt=mk, ms=8, color=col, mec="white", mew=1.5, elinewidth=2, capsize=0)
for fam_rows, txt in ((cab, "cable-in"), (noc, "no-cable")):
    ys = [y[rows.index(r)] for r in fam_rows]
    ax1.axhspan(min(ys) - 0.45, max(ys) + 0.45, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax1.text(XL[0] + 0.1, max(ys) + 0.3, txt, color=MUTED, fontsize=8, va="center")
ytop = y[rows.index(noc[-1])] - 0.5  # reference lines stop above the off-scale row
ax1.plot([ref["t1"]] * 2, [ytop, len(rows)], color=BLUE, lw=1, ls=":", zorder=0)
ax1.plot([ref["t2"]] * 2, [ytop, len(rows)], color=ORANGE, lw=1, ls=":", zorder=0)
ax1.plot([], [], "o", color=BLUE, ms=8, label="Run 1 (1.00 m, 30 Nov)")
ax1.plot([], [], "s", color=ORANGE, ms=8, label="Run 2 (1.36 m, 1 Dec)")
fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.42, 1.0))
ax1.set(xlim=XL, yticks=y, xlabel="Peak time, interval minus delay cable (ns)",
        title="Peak position by calibration method")
ax1.set_yticklabels(labels)
ax1.set_ylim(-0.7, len(rows) - 0.3)

# right: Run 2 - Run 1, with the physical expectation
for yi, r in zip(y, rows):
    ax2.errorbar(r["d"], yi, xerr=r["ed"], fmt="D", ms=7, color=INK, mec="white", mew=1.5, elinewidth=2, capsize=0)
dmin = tof["Run 2"] - tof["Run 1"]
ax2.axvspan(dmin, 5, color=BLUE, alpha=0.12, lw=0)
ax2.axvline(dmin, color=BLUE, lw=1.5)
ax2.text(dmin + 0.15, -0.5, f"expected\n≥ +{dmin:.1f} ns\n(36 cm\nmore at ≤ c)", color=INK, fontsize=8.5,
         va="bottom")
ax2.axvline(0, color=MUTED, lw=0.8)
ax2.set(xlim=(-6, 5), xlabel="Run 2 − Run 1 (ns)", title="Difference between the runs")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out / "method_comparison.png", dpi=180)
print(f"\nwrote {out / 'method_comparison.png'}, method_comparison.csv, method_comparison.txt")
