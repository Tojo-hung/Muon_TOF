"""Run 1 timing peak with its Gaussian + constant fit, on the calibrated time axis."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

here = Path(__file__).parent
v, n = np.loadtxt(here / "Run1_1m_30-11-2026.csv", delimiter=",", unpack=True)
DELAY_NS = 200  # delay cable
to_ns = lambda volts: 43.859 * volts + 22.51 - DELAY_NS  # ORTEC 462 calibration


def gauss(x, A, mu, sigma, C):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + C


k = (v > 4.2) & (v < 4.75)  # same window as fit_run1.py
p, _ = curve_fit(gauss, v[k], n[k], p0=[9e3, 4.48, 0.1, 100],
                 sigma=np.sqrt(n[k]), absolute_sigma=True)
mu, sigma = to_ns(p[1]), 43.859 * abs(p[2])

fig, ax = plt.subplots(figsize=(10, 5.5))
t = to_ns(v)
ax.plot(t, n, "o", ms=4, color="#52514e", label="data")
x = np.linspace(v[k].min() - 0.01, v[k].max() + 0.01, 500)
ax.plot(to_ns(x), gauss(x, *p), color="#2a78d6", lw=2, label="Gaussian + constant fit")
ax.axvline(mu, color="#999994", lw=1, ls="--")
ax.text(0.03, 0.95, f"mean = {mu:.1f} ns\nsigma = {sigma:.1f} ns", transform=ax.transAxes, va="top")
ax.set(xlim=(-20, 60), ylim=(0, n[k].max() * 1.15), xlabel="Time minus 200 ns delay cable (ns)",
       ylabel="Counts per 0.877 ns bin", title="Run 1, 1 m: timing peak")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(here / "Run1_peak_time_minus_delay.png", dpi=180)
print(mu, sigma)
