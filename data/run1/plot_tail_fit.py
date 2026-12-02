"""Exponential + constant fit to the late-time side of the Run 1 timing peak (cable-in calibration)."""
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
v, n = np.loadtxt(here / "Run1_1m_30-11-2026.csv", delimiter=",", unpack=True)
t = t_minus_cable(v)  # interval minus the delay cable
# tail fit window: the same MCA bins as before the recalibration (was 24-60 ns on the old "minus 200 ns" axis)
LO, HI = float(t_minus_cable(4.594)), float(t_minus_cable(5.415))


def gauss(x, A, mu, sigma, C):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + C


def expo(x, A, tau, C):
    return A * np.exp(-(x - LO) / tau) + C


def fit(f, k, p0):
    p, cov = curve_fit(f, t[k], n[k], p0=p0, sigma=np.sqrt(n[k]), absolute_sigma=True,
                       maxfev=20000)
    chi = ((n[k] - f(t[k], *p)) ** 2 / n[k]).sum() / (k.sum() - len(p))
    return p, np.sqrt(np.diag(cov) * max(chi, 1)), chi


kg = (v > 4.2) & (v < 4.75)  # same window as the earlier Gaussian fit
g, _, _ = fit(gauss, kg, [9e3, 11, 3.5, 100])
ke = (t > LO) & (t < HI)
e, err, chi = fit(expo, ke, [3000, 3.5, 40])

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(t, n, "o", ms=4, color="#52514e", label="data")
x = np.linspace(t[kg].min(), t[kg].max(), 400)
ax.plot(x, gauss(x, *g), color="#2a78d6", lw=1.5, label="Gaussian + constant")
x = np.linspace(LO, HI, 400)
ax.plot(x, expo(x, *e), color="#eb6834", lw=2.5, label=f"exponential + constant, {LO:.0f} to {HI:.0f} ns")
ax.axvline(g[1], color="#999994", lw=1, ls="--")
ax.text(0.03, 0.95, f"Gaussian mean = {g[1]:.1f} ns\n"
        f"tail decay constant = {e[1]:.2f} ± {err[1]:.2f} ns\n"
        f"constant = {e[2]:.0f} ± {err[2]:.0f}\nchi2/ndf = {chi:.1f}",
        transform=ax.transAxes, va="top")
ax.set(yscale="log", xlim=(-20, 60), ylim=(10, 3e4), xlabel="Time minus delay cable (ns)",
       ylabel=f"Counts per {BIN_NS:.3f} ns bin (log)", title="Run 1, 1 m: late-time tail")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(here / "Run1_tail_fit.png", dpi=180)
print(g, e, err, chi)
