"""Run 2 (1.36 m) timing spectrum on the original first-guess calibration
(t = (V + 0.51) / 0.02278), with the first peak of the 220 ns cable test subtracted and 20 ns added."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

here = Path(__file__).parent
A, B = 0.02278, -0.51  # V/ns, V
to_ns = lambda volts: (volts - B) / A

cv, cn = np.loadtxt(here.parents[1] / "calibration" / "cabletest_220ns.csv", delimiter=",", unpack=True)
i = np.flatnonzero(cn)
g = np.split(i, np.flatnonzero(np.diff(i) > 2) + 1)[0]
T0 = to_ns(np.average(cv[g], weights=cn[g]))  # first cable-test peak
OFFSET = 20  # ns added after subtracting T0

v, n = np.loadtxt(here / "run2_1-36m_dec1.csv", delimiter=",", unpack=True)
t = to_ns(v) - T0 + OFFSET

gauss = lambda x, a, mu, s, c: a * np.exp(-0.5 * ((x - mu) / s) ** 2) + c
pk = t[n.argmax()]
k = np.abs(t - pk) < 15
p, _ = curve_fit(gauss, t[k], n[k], p0=[n.max(), pk, 4, 10], sigma=np.sqrt(np.maximum(n[k], 1)))

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(t, n, "o", ms=3, color="#52514e", label="data")
x = np.linspace(t[k].min(), t[k].max(), 400)
ax.plot(x, gauss(x, *p), color="#2a78d6", lw=2, label="Gaussian + constant fit")
ax.axvline(p[1], color="#999994", lw=1, ls="--")
ax.text(0.03, 0.95, f"mean = {p[1]:.1f} ns\nsigma = {abs(p[2]):.1f} ns", transform=ax.transAxes, va="top")
ax.set(xlim=(-40, 100), xlabel=f"Time minus first cable-test peak ({T0:.1f} ns) + {OFFSET} ns",
       ylabel=f"Counts per {0.02 / A:.3f} ns bin", title="Run 2, 1.36 m: timing, t = (t - cable peak) + 20 ns")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(here / "run2_time_minus_cable_peak.png", dpi=180)
print(T0, p)
