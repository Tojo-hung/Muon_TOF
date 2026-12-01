"""Coan et al. (2006) decay model, N = A exp(-t/tau) + B, tried on Run 1.
t is left in volts (no TAC calibration), so this is a test of shape, not a lifetime measurement."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

here = Path(__file__).parent
v, n = np.loadtxt(here / "Run1_1m_30-11-2026.csv", delimiter=",", unpack=True)


def fit(lo, hi):
    k = (v > lo) & (v < hi)
    x, y = v[k], n[k]
    model = lambda q: np.exp(q[0] - (x - lo) / np.exp(q[1])) + np.exp(q[2])

    def nll(q):  # Poisson likelihood
        m = model(q)
        return np.sum(m - y * np.log(m))

    best = min((minimize(nll, [np.log(y.max()), np.log(t), np.log(y.min() + 1)],
                         method="Nelder-Mead",
                         options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9})
                for t in (0.1, 0.5, 2)), key=lambda r: r.fun)
    m = model(best.x)
    dev = 2 * np.sum(m - y + y * np.log(np.maximum(y, 1e-12) / m))
    return x, y, m, np.exp(best.x[1]), np.exp(best.x[2]), dev / (len(x) - 3)


fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex="col",
                         gridspec_kw={"height_ratios": [3, 1]})
for (top, bot), (lo, hi) in zip(axes.T, [(0.12, 2.0), (1.0, 4.0), (5.0, 9.0)]):
    x, y, m, tau, B, chi = fit(lo, hi)
    top.errorbar(x, y, np.sqrt(y), fmt="o", ms=2.5, color="#52514e", label="data")
    top.plot(x, m, color="#2a78d6", lw=2, label="fit")
    top.set(yscale="log", title=f"{lo:g} to {hi:g} V\ntau = {tau:.3g} V, B = {B:.3g}, deviance/ndf = {chi:.1f}")
    top.legend(frameon=False)
    bot.axhline(0, color="#999994", lw=0.8)
    bot.plot(x, (y - m) / np.sqrt(m), "o", ms=2.5, color="#2a78d6")
    bot.set_xlabel("MCA input voltage (V)")
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
    print(f"{lo}-{hi} V: tau={tau:.4f} V, B={B:.2f}, deviance/ndf={chi:.2f}")
axes[0, 0].set_ylabel("Counts per 0.02 V bin")
axes[1, 0].set_ylabel("(data - fit) / error")
fig.suptitle("Run 1 against N = A exp(-t/tau) + B (shape test only, not a muon lifetime)")
fig.tight_layout()
fig.savefig(here / "Run1_lifetime_model.png", dpi=180)
