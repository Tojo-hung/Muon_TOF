"""Calibration from the cable-in datasets only. The no-cable runs are ignored.

Assumption: the delay cable is exactly 200 ns, so a calibrator peak k of period P sits at t = 200 + kP
(the first peak of cabletest_220ns, 20 ns period, is at 220 ns).
Fit: straight line through the 10 lowest cable peaks (t <= 260 ns), the region where Run 1 and Run 2 sit.

Inputs : ../200ns_delay_cable/cabletest_{10ns,220ns,40ns}.csv, ../../data/run1, ../../data/run2
Outputs: plots/*.png, cable_only_peaks.csv, cable_only_results.txt
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

here = Path(__file__).resolve().parent
cab = here.parent / "200ns_delay_cable"
root = here.parents[1]
out = here / "plots"
out.mkdir(exist_ok=True)
W = 0.02          # MCA bin width (V)
CABLE = 200.0     # assumed cable delay (ns)
T_MAX_FIT = 260.0
COL = {10: "#2a78d6", 20: "#2a9d5c", 40: "#d6552a"}
RUNCOL = {"Run 1 (1 m, 30 Nov)": "#52514e", "Run 2 (1.36 m, 1 Dec)": "#8a3ffc"}
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def peaks(v, n):
    """Centroid and its error for each group of non-empty bins (counting + bin-width term)."""
    idx = np.flatnonzero(n > 0)
    res = []
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1):
        N = n[g].sum()
        c = np.average(v[g], weights=n[g])
        s2 = np.average((v[g] - c) ** 2, weights=n[g])
        res.append((c, np.sqrt((s2 + W ** 2 / 12) / N), N))
    return res


# ------------------------------------------------------------------ cable spectra and peaks
v, n10 = np.loadtxt(cab / "cabletest_10ns.csv", delimiter=",", unpack=True)
_, n20 = np.loadtxt(cab / "cabletest_220ns.csv", delimiter=",", unpack=True)
_, n40 = np.loadtxt(cab / "cabletest_40ns.csv", delimiter=",", unpack=True)
n40 = n40 - n10  # the 40 ns file also holds the 10 ns run (MCA not cleared)
spectra = {10: n10, 20: n20, 40: n40}
rows = []  # period, k, set time, V, sV, counts
for P, n in spectra.items():
    for k, (c, e, N) in enumerate(peaks(v, n), start=1):  # first peak is k = 1
        rows.append((P, k, CABLE + k * P, c, e, N))
R = np.array(rows)
P_, k_, T, V, sV, N = R.T

# ------------------------------------------------------------------ fit
m = T <= T_MAX_FIT
Xf = np.column_stack([T[m], np.ones(m.sum())])
(a, b), *_ = np.linalg.lstsq(Xf, V[m], rcond=None)
resid = V - (a * T + b)
cov = np.linalg.inv(Xf.T @ Xf) * np.sum(resid[m] ** 2) / (m.sum() - 2)
to_ns = lambda volts: (np.asarray(volts) - b) / a
BIN = W / a
say(f"CABLE-ONLY CALIBRATION (cable assumed {CABLE:.0f} ns, fit to {m.sum()} peaks with t <= {T_MAX_FIT:.0f} ns)")
say(f"  V = {a * 1e3:.3f} +/- {np.sqrt(cov[0, 0]) * 1e3:.3f} mV/ns * t + ({b:.4f} +/- {np.sqrt(cov[1, 1]):.4f}) V")
say(f"  t = {1 / a:.3f} * V + {-b / a:.2f} ns;  bin = {BIN:.3f} ns;  0 V -> {to_ns(0):.1f} ns, 10 V -> {to_ns(10):.1f} ns")
say(f"  rms residual (fitted peaks) {np.std(resid[m]) / a:.2f} ns")


def t_err(volts, s_volts):
    ga, gb = -(volts - b) / a ** 2, -1 / a
    return np.sqrt(ga ** 2 * cov[0, 0] + gb ** 2 * cov[1, 1] + 2 * ga * gb * cov[0, 1] + (s_volts / a) ** 2)


# ------------------------------------------------------------------ Run 1 and Run 2 peaks
g = lambda x, A, mu, s, C: A * np.exp(-0.5 * ((x - mu) / s) ** 2) + C
runs = {}
# fit windows as in data/run1/fit_run1.py (4.20-4.75 V) and data/run2/plot_run2_time.py (+/-15 ns around the max)
for lab, f, win in [("Run 1 (1 m, 30 Nov)", root / "data/run1/Run1_1m_30-11-2026.csv", (4.20, 4.75)),
                    ("Run 2 (1.36 m, 1 Dec)", root / "data/run2/run2_1-36m_dec1.csv", None)]:
    rv, rn = np.loadtxt(f, delimiter=",", unpack=True)
    w = (rv > win[0]) & (rv < win[1]) if win else np.abs(rv - rv[rn.argmax()]) < 15 * a
    vm = rv[w][rn[w].argmax()]
    p, c = curve_fit(g, rv[w], rn[w], p0=[rn[w].max(), vm, 0.08, 10], sigma=np.sqrt(np.maximum(rn[w], 1)), absolute_sigma=True)
    chi = np.sum(((rn[w] - g(rv[w], *p)) / np.sqrt(np.maximum(rn[w], 1))) ** 2) / (w.sum() - 4)
    sV_ = np.sqrt(c[1, 1] * max(chi, 1))
    runs[lab] = dict(v=rv, n=rn, p=p, w=w, t=to_ns(p[1]), st=t_err(p[1], sV_), sig=abs(p[2]) / a)
say()
for lab, r in runs.items():
    say(f"{lab}: peak {r['p'][1]:.4f} V -> {r['t']:.2f} +/- {r['st']:.2f} ns "
        f"(minus {CABLE:.0f} ns: {r['t'] - CABLE:.2f} ns), sigma {r['sig']:.2f} ns")
r1, r2 = runs.values()
say(f"Run 2 - Run 1 = {r2['t'] - r1['t']:.2f} ns")
say(f"Lowest calibration peak: {V.min():.4f} V = {to_ns(V.min()):.1f} ns "
    f"(Run 2 is {to_ns(V.min()) - r2['t']:.1f} ns below it: extrapolated)")

with open(here / "cable_only_peaks.csv", "w") as fh:
    fh.write("period_ns,k,set_time_ns,centroid_V,sigma_V,counts,used_in_fit,fitted_time_ns,residual_ns\n")
    for (P, k, t, c, e, cnt), u, rr in zip(rows, m, resid):
        fh.write(f"{P:.0f},{k:.0f},{t:.0f},{c:.5f},{e:.5f},{cnt:.0f},{int(u)},{to_ns(c):.3f},{rr / a:.3f}\n")
(here / "cable_only_results.txt").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ plot 1: cable spectra on the time axis
t_axis = to_ns(v)
fig, axs = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
for ax, (P, n) in zip(axs, spectra.items()):
    ax.bar(t_axis, n, width=BIN, color=COL[P])
    for c, e, cnt in peaks(v, n):
        ax.annotate(f"{to_ns(c):.0f}", (to_ns(c), n[np.abs(v - c) < 0.03].max()), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, n.max() * 1.35)
    ax.set_ylabel("Counts")
    ax.set_title(f"Cable test, period {P} ns ({n.sum():.0f} counts)", fontsize=10, loc="left")
    style(ax)
axs[-1].set(xlim=(200, 460), xlabel=f"Time (ns), t = {1 / a:.2f} V + {-b / a:.1f}  (cable = {CABLE:.0f} ns)")
fig.suptitle("Cable-in calibration data on the cable-only time scale (labels: fitted time, ns)")
fig.tight_layout()
fig.savefig(out / "1_cable_spectra_time.png", dpi=160)
plt.close(fig)

# ------------------------------------------------------------------ plot 2: calibration fit with runs marked
fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
for P in (10, 20, 40):
    s = P_ == P
    for sel, fill in ((s & m, COL[P]), (s & ~m, "none")):
        top.plot(T[sel], V[sel], "o", ms=5, color=COL[P], mfc=fill, label=f"period {P} ns" if fill != "none" else None)
        bot.errorbar(T[sel], resid[sel] / a, sV[sel] / a, fmt="o", ms=5, color=COL[P], mfc=fill)
x = np.array([195, 460])
top.plot(x, a * x + b, color="#999994", lw=1, label="fit (filled points)")
for lab, r in runs.items():
    top.axhline(r["p"][1], color=RUNCOL[lab], ls="--", lw=1)
    top.annotate(f"{lab}: {r['p'][1]:.3f} V → {r['t']:.1f} ns", (r["t"], r["p"][1]),
                 xytext=(250, 4.25 if "1 (" in lab else 4.0), textcoords="data", color=RUNCOL[lab], fontsize=8,
                 arrowprops=dict(arrowstyle="-", color=RUNCOL[lab], lw=0.6))
    top.plot(r["t"], r["p"][1], "D", color=RUNCOL[lab], ms=6)
top.set(ylabel="Peak voltage (V)",
        title=f"Cable-only calibration: t = {1 / a:.3f} V + {-b / a:.2f} ns   ({BIN:.3f} ns per bin)")
top.legend(frameon=False, loc="upper left", fontsize=8)
bot.axhline(0, color="#999994", lw=0.8)
bot.axvline(T_MAX_FIT, color="#999994", lw=0.8, ls=":")
bot.set(xlabel="Set time 200 + k × period (ns)", ylabel="Residual (ns)")
style(top); style(bot)
fig.tight_layout()
fig.savefig(out / "2_calibration_fit.png", dpi=160)
plt.close(fig)

# ------------------------------------------------------------------ plot 3: zoom where the runs sit
fig, ax = plt.subplots(figsize=(10, 5))
ax2 = ax.twinx()
for lab, r in runs.items():
    tt = to_ns(r["v"])
    ax.step(tt, r["n"] / r["n"].max(), where="mid", color=RUNCOL[lab], lw=1.5,
            label=f"{lab}: {r['t']:.1f} ns, σ = {r['sig']:.1f} ns")
    ax.axvline(r["t"], color=RUNCOL[lab], ls="--", lw=1)
for P in (10, 20, 40):
    ax2.bar(t_axis, spectra[P], width=BIN, color=COL[P], alpha=0.45, label=f"cable test {P} ns")
ax.set(xlim=(185, 265), ylim=(0, 1.15), xlabel="Time (ns), cable = 200 ns", ylabel="Run counts (normalised to peak)")
ax2.set(ylim=(0, 3 * n20.max()), ylabel="Cable-test counts")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper right")
ax.set_title("Run peaks against the calibration peaks (Run 2 lies below the lowest one, 210 ns)")
ax.spines[["top"]].set_visible(False)
ax2.spines[["top"]].set_visible(False)
fig.tight_layout()
fig.savefig(out / "3_runs_vs_calibration_peaks.png", dpi=160)
plt.close(fig)

# ------------------------------------------------------------------ plot 4: full run spectra on the time scale
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for ax, (lab, r) in zip(axs, runs.items()):
    tt = to_ns(r["v"])
    ax.stairs(r["n"], np.append(tt - BIN / 2, tt[-1] + BIN / 2), fill=True, color=RUNCOL[lab], alpha=0.8)
    ax.axvline(r["t"], color="#d6552a", ls="--", lw=1)
    ax.text(r["t"] + 5, r["n"].max() * 0.3, f"peak {r['t']:.1f} ns", color="#d6552a", fontsize=9)
    ax.set(yscale="log", ylim=(0.7, None), ylabel="Counts per bin")
    ax.set_title(lab, fontsize=10, loc="left")
    ax.axvspan(to_ns(V[m].min()), to_ns(V[m].max()), color="#2a9d5c", alpha=0.15)
    style(ax)
axs[-1].set(xlim=(to_ns(0), to_ns(10)),
            xlabel="Time (ns), cable = 200 ns  (green band: 210-260 ns, the calibration peaks used in the fit)")
fig.suptitle("Run 1 and Run 2 on the cable-only time scale")
fig.tight_layout()
fig.savefig(out / "4_run_spectra_time.png", dpi=160)
plt.close(fig)
