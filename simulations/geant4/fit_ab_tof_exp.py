"""Fit an exponential tail a*exp(-(t - t_peak)/tau) to each Geant4 A -> B time histogram of
plot_ab_tof.py (same 0.5 ns window, 0.01 ns bins), fitted from the peak bin to the end of the window.
Run after run_geant4_tof.py."""
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import muon_tof_sim as sim          # noqa: E402
import matplotlib.pyplot as plt     # noqa: E402

OUT = os.path.join(HERE, "output")
SPAN, BIN = 0.5, 0.01

sim.style()
fig, axes = plt.subplots(4, 2, figsize=(10, 12), sharey=True)
print(f"{'h (cm)':>7} {'t_peak (ns)':>12} {'tau (ns)':>14} {'chi2/ndf':>9}")
for ax, h in zip(axes.flat, range(50, 351, 50)):
    d = np.genfromtxt(os.path.join(OUT, f"hits_{h}.csv"), delimiter=",", names=True)
    m = (d["tinA"] >= 0) & (d["tinB"] >= 0)
    w = d["weight"][m]
    t = (0.5 * (d["tinB"] + d["toutB"]) - 0.5 * (d["tinA"] + d["toutA"]))[m]
    start = h / sim.C - 0.05
    bins = start + BIN * np.arange(round(SPAN / BIN) + 1)
    norm = w.sum() * BIN
    y = np.histogram(t, bins, weights=w)[0] / norm
    err = np.sqrt(np.histogram(t, bins, weights=w**2)[0]) / norm   # weighted-count error
    x = 0.5 * (bins[1:] + bins[:-1])
    k = int(np.argmax(y))
    xs, ys, es = x[k:], y[k:], np.where(err[k:] > 0, err[k:], err[err > 0].min())
    f = lambda s, a, tau: a * np.exp(-(s - x[k]) / tau)
    p, cov = curve_fit(f, xs, ys, p0=[y[k], 0.1], sigma=es, absolute_sigma=True)
    chi2 = np.sum(((ys - f(xs, *p)) / es)**2) / (len(xs) - 2)
    print(f"{h:7d} {x[k]:12.3f} {p[1]:8.4f} ± {np.sqrt(cov[1, 1]):.4f} {chi2:9.2f}")
    ax.stairs(y, bins, fill=True, color=sim.SERIES[0], alpha=0.6)
    xx = np.linspace(x[k], bins[-1], 200)
    ax.plot(xx, f(xx, *p), color="k", lw=1.5, label=f"τ = {p[1]:.3f} ± {np.sqrt(cov[1, 1]):.3f} ns")
    ax.set(title=f"h = {h} cm", xlim=(bins[0], bins[-1]), xlabel="time from A to B (ns)",
           ylabel="probability density (1/ns)")
    ax.yaxis.set_tick_params(labelleft=True)
    ax.legend(loc="upper right", frameon=False)
axes[3, 1].remove()
fig.tight_layout()
path = os.path.join(OUT, "geant4_ab_tof_expfit.png")
fig.savefig(path)
print(path)
