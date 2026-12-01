"""Coan et al. (2006) model N = A exp(-t/tau) + B on the right side of the Run 2 timing peak.
Same axis as plot_run2_time.py. Poisson likelihood, as in run1/fit_lifetime_model.py."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

here = Path(__file__).parent
A_, B_ = 0.02278, -0.51
to_ns = lambda volts: (volts - B_) / A_
cv, cn = np.loadtxt(here.parents[1] / "calibration" / "cabletest_220ns.csv", delimiter=",", unpack=True)
i = np.flatnonzero(cn)
g = np.split(i, np.flatnonzero(np.diff(i) > 2) + 1)[0]
T0 = to_ns(np.average(cv[g], weights=cn[g]))
v, n = np.loadtxt(here / "run2_1-36m_dec1.csv", delimiter=",", unpack=True)
t = to_ns(v) - T0 + 20


def fit(lo, hi):
    k = (t > lo) & (t < hi)
    x, y = t[k], n[k]
    model = lambda q: np.exp(q[0] - (x - lo) / np.exp(q[1])) + np.exp(q[2])
    nll = lambda q: np.sum(model(q) - y * np.log(model(q)))
    best = min((minimize(nll, [np.log(y.max()), np.log(s), np.log(y.min() + 1)], method="Nelder-Mead",
                         options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9}) for s in (2, 5, 20)),
               key=lambda r: r.fun)
    m = model(best.x)
    dev = 2 * np.sum(m - y + y * np.log(np.maximum(y, 1e-12) / m))
    return x, y, m, np.exp(best.x[1]), np.exp(best.x[2]), dev / (len(x) - 3)


ranges = [(9, 40), (12, 40), (15, 40), (9, 25), (12, 25)]
for lo, hi in ranges:
    _, _, _, tau, B, d = fit(lo, hi)
    print(f"{lo}-{hi} ns: tau={tau:.2f} ns, B={B:.2f}, deviance/ndf={d:.2f}")

lo, hi = 9, 40
x, y, m, tau, B, d = fit(lo, hi)
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.errorbar(t, n, np.sqrt(n), fmt="o", ms=3, color="#52514e", label="data")
ax.plot(x, m, color="#2a78d6", lw=2, label=f"A exp(-t/tau) + B, {lo}-{hi} ns")
ax.text(0.97, 0.7, f"tau = {tau:.1f} ns\nB = {B:.1f}\ndeviance/ndf = {d:.1f}", transform=ax.transAxes, ha="right", va="top")
ax.set(xlim=(-10, 60), yscale="log", ylim=(0.5, 1e4), xlabel="Time minus first cable-test peak + 20 ns (ns)",
       ylabel="Counts per 0.878 ns bin", title="Run 2: decay model on the right side of the peak")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(here / "run2_tail_fit.png", dpi=180)
