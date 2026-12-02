"""Run 2 (1.36 m) timing spectrum on the cable-in calibration: time = start-stop interval minus the delay cable."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "calibration"))
from tof_calibration import t_minus_cable, BIN_NS  # cable-in calibration (report/calibration_report.pdf)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

here = Path(__file__).parent


v, n = np.loadtxt(here / "run2_1-36m_dec1.csv", delimiter=",", unpack=True)
t = t_minus_cable(v)  # interval minus the delay cable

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
ax.set(xlim=(-40, 100), xlabel="Time minus delay cable (ns)",
       ylabel=f"Counts per {BIN_NS:.3f} ns bin", title="Run 2, 1.36 m: timing peak (cable-in calibration)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(here / "run2_time_minus_cable_peak.png", dpi=180)
print(p)
