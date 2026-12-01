"""
Is the time-of-flight distribution Gaussian or exponential?  Run after run_geant4_tof.py.

Columns: time inside paddle A (Geant4), A -> B time (Geant4), and the measured stop - start time of
muon_tof_sim.py (adds light travel to the PMTs and timing jitter). Each histogram gets a least-squares
Gaussian and exponential-tail fit. "mismatch" is the share of probability a curve puts in the wrong place
(half the summed |data - curve|): 0 % is a perfect description.
"""
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import muon_tof_sim as sim          # noqa: E402
import matplotlib.pyplot as plt     # noqa: E402

OUT = os.path.join(HERE, "output")
HEIGHTS = [50, 200, 350]


def gauss(t, a, mu, sd):
    return a * np.exp(-0.5 * ((t - mu) / sd)**2)


def expo(t, a, tau, t0):
    return a * np.exp(-(t - t0) / tau)


def fit(t, w):
    """Histogram the central 99 % and fit both shapes. The exponential is fitted from the peak upwards."""
    lo, hi = sim.wquantile(t, w, [0.005, 0.995])
    edges = np.linspace(lo, hi, 81)
    y = np.histogram(t, edges, weights=w)[0] / w.sum() / np.diff(edges)
    x, dx = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    mu = sim.wmean(t, w)
    k = int(np.argmax(y))
    pg = curve_fit(gauss, x, y, p0=[y.max(), x[k], (hi - lo) / 10], maxfev=20000)[0]
    pe = curve_fit(lambda s, a, tau: expo(s, a, tau, x[k]), x[k:], y[k:],
                   p0=[y.max(), max(mu - x[k], dx)], maxfev=20000)[0]
    yg = gauss(x, *pg)
    ye = np.where(x >= x[k], expo(x, *pe, x[k]), 0.0)
    miss = [0.5 * np.sum(np.abs(y - m)) * dx for m in (yg, ye)]
    sd = sim.wstd(t[(t >= lo) & (t <= hi)], w[(t >= lo) & (t <= hi)])
    m = sim.wmean(t[(t >= lo) & (t <= hi)], w[(t >= lo) & (t <= hi)])
    inside = (t >= lo) & (t <= hi)
    skew = sim.wmean((t[inside] - m)**3, w[inside]) / sd**3
    return edges, x, y, yg, ye, miss, skew


def main():
    py = {int(r["h"]): r["events"] for r in sim.simulate(n=300_000, keep_events=True)}
    sim.style()
    fig, axes = plt.subplots(len(HEIGHTS), 3, figsize=(14, 10))
    titles = ["Inside paddle A (Geant4)", "Paddle A to B (Geant4)", "Measured, with detector (Python)"]
    units = ["ps", "ns", "ns"]
    print(f"{'h':>4} {'quantity':<34} {'skew':>6} {'Gauss mismatch':>15} {'exp mismatch':>13}")
    for i, h in enumerate(HEIGHTS):
        d = np.genfromtxt(os.path.join(OUT, f"hits_{h}.csv"), delimiter=",", names=True)
        m = (d["tinA"] >= 0) & (d["tinB"] >= 0)
        w = d["weight"][m]
        series = [((d["toutA"] - d["tinA"])[m] * 1e3, w),
                  ((0.5 * (d["tinB"] + d["toutB"]) - 0.5 * (d["tinA"] + d["toutA"]))[m], w),
                  (py[h]["t_meas"], py[h]["w"])]
        for j, (t, wt) in enumerate(series):
            edges, x, y, yg, ye, miss, skew = fit(t, wt)
            print(f"{h:4d} {titles[j]:<34} {skew:6.2f} {miss[0]:15.1%} {miss[1]:13.1%}")
            ax = axes[i, j]
            ax.stairs(y, edges, color="#a9a8a3", fill=True, label="simulation")
            ax.plot(x, yg, color=sim.SERIES[0], label="Gaussian fit")
            ax.plot(x[ye > 0], ye[ye > 0], color=sim.SERIES[1], ls="--", label="exponential fit")
            ax.set(xlabel=f"time ({units[j]})", ylim=(0, y.max() * 1.25))
            ax.set_title(f"{titles[j]}, h = {h} cm", fontsize=10)
            ax.text(0.97, 0.62, f"mismatch\nGaussian {miss[0]:.0%}\nexponential {miss[1]:.0%}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=sim.INK2)
        axes[i, 0].set_ylabel("probability density")
    axes[0, 0].legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tof_shape_fits.png"))


if __name__ == "__main__":
    main()
