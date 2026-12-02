"""Coan et al. (2006) model on the LEFT (early) side of the Run 2 timing peak, mirrored in time:
N = A exp(+(t - t_hi)/tau) + B, so tau is the e-folding time of the rise. Same axis, calibration and
Poisson likelihood as fit_run2_tail.py (right side), so the two taus compare directly."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "calibration"))
from tof_calibration import t_minus_cable, BIN_NS  # cable-in calibration (report/calibration_report.pdf)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

here = Path(__file__).parent
v, n = np.loadtxt(here / "run2_1-36m_dec1.csv", delimiter=",", unpack=True)
t = t_minus_cable(v)  # interval minus the delay cable


def fit(lo, hi):
    k = (t > lo) & (t < hi)
    x, y = t[k], n[k]
    model = lambda q: np.exp(q[0] + (x - hi) / np.exp(q[1])) + np.exp(q[2])
    nll = lambda q: np.sum(model(q) - y * np.log(model(q)))
    best = min((minimize(nll, [np.log(y.max()), np.log(s), np.log(y.min() + 1)], method="Nelder-Mead",
                         options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9}) for s in (2, 5, 20)),
               key=lambda r: r.fun)
    m = model(best.x)
    dev = 2 * np.sum(m - y + y * np.log(np.maximum(y, 1e-12) / m))
    # tau error from the curvature of -lnL in log(tau) (numerical second derivative)
    h = 1e-3
    def prof(lt):
        return min(minimize(lambda q: nll([q[0], lt, q[1]]), [best.x[0], best.x[2]], method="Nelder-Mead",
                            options={"xatol": 1e-9, "fatol": 1e-10}).fun for _ in (0,))
    c = (prof(best.x[1] + h) - 2 * best.fun + prof(best.x[1] - h)) / h**2
    tau = np.exp(best.x[1])
    return x, y, m, tau, tau / np.sqrt(c), np.exp(best.x[2]), dev / (len(x) - 3)


ranges = [(-40, 4), (-40, 2), (-40, 0), (-25, 4), (-25, 2), (-60, 4)]
for lo, hi in ranges:
    _, _, _, tau, err, B, d = fit(lo, hi)
    print(f"{lo}-{hi} ns: tau={tau:.2f} ± {err:.2f} ns, B={B:.2f}, deviance/ndf={d:.2f}")

lo, hi = -40, 4
x, y, m, tau, err, B, d = fit(lo, hi)
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.errorbar(t, n, np.sqrt(n), fmt="o", ms=3, color="#52514e", label="data")
ax.plot(x, m, color="#eb6834", lw=2, label=f"A exp(+(t - t$_{{hi}}$)/tau) + B, {lo} to {hi} ns")
ax.text(0.03, 0.7, f"tau = {tau:.2f} ± {err:.2f} ns\nB = {B:.2f}\ndeviance/ndf = {d:.1f}", transform=ax.transAxes,
        ha="left", va="top")
ax.set(xlim=(-60, 60), yscale="log", ylim=(0.5, 1e4), xlabel="Time minus delay cable (ns)",
       ylabel=f"Counts per {BIN_NS:.3f} ns bin", title="Run 2: decay model on the left side of the peak")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(here / "run2_left_fit.png", dpi=180)
print(here / "run2_left_fit.png")
