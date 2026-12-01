"""Windowed fits to Run 1: exponential + constant below 2 V, Gaussian + constant on the peak."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

here = Path(__file__).parent
v, n = np.loadtxt(here / "Run1_1m_30-11-2026.csv", delimiter=",", unpack=True)


def expo(x, A, V0, C):
    return A * np.exp(-x / V0) + C


def gauss(x, A, mu, sigma, C):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + C


# model, fit window, view window, start values, parameter names, title, y scale
FITS = [
    (expo, (0.12, 2.0), (0.0, 2.0), [1e5, 0.1, 200], ["A", "V0 (V)", "C"],
     "Exponential + constant, 0.12 to 2 V", "log"),
    (gauss, (4.2, 4.75), (3.9, 5.1), [9e3, 4.48, 0.1, 100], ["A", "mu (V)", "sigma (V)", "C"],
     "Gaussian + constant, 4.2 to 4.75 V", "linear"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex="col",
                         gridspec_kw={"height_ratios": [3, 1]})
for (top, bot), (f, win, view, p0, names, title, scale) in zip(axes.T, FITS):
    k = (v > win[0]) & (v < win[1])
    err = np.sqrt(np.maximum(n, 1))  # Poisson
    p, cov = curve_fit(f, v[k], n[k], p0=p0, sigma=err[k], absolute_sigma=True, maxfev=20000)
    pull = (n[k] - f(v[k], *p)) / err[k]
    chi = (pull ** 2).sum() / (k.sum() - len(p))
    perr = np.sqrt(np.diag(cov) * max(chi, 1))  # inflate errors for the poor fit

    s = (v > view[0]) & (v < view[1])
    top.errorbar(v[s], n[s], err[s], fmt="o", ms=3, color="#52514e", label="data")
    x = np.linspace(*win, 500)
    top.plot(x, f(x, *p), color="#2a78d6", lw=2, label="fit")
    top.axvspan(*win, color="#2a78d6", alpha=0.07, label="fit window")
    text = "\n".join(f"{m} = {a:.4g} ± {e:.2g}" for m, a, e in zip(names, p, perr))
    top.text(0.97, 0.68, text + f"\nchi2/ndf = {chi:.0f}", transform=top.transAxes,
             ha="right", va="top", fontsize=9)
    top.set(yscale=scale, title=title, xlim=view, ylabel="Counts per 0.02 V bin")
    top.legend(loc="upper right", frameon=False)
    bot.axhline(0, color="#999994", lw=0.8)
    bot.plot(v[k], pull, "o", ms=3, color="#2a78d6")
    bot.set(xlabel="MCA input voltage (V)", ylabel="(data - fit) / error")
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
    print(title, dict(zip(names, zip(p.round(5), perr.round(5)))), "chi2/ndf", round(chi, 1),
          "max |pull|", round(np.abs(pull).max(), 1))
    if f is gauss:
        print("area above C (counts):", round(p[0] * abs(p[2]) * np.sqrt(2 * np.pi) / 0.02))

fig.suptitle("Run 1, 1 m, 30-11-2026: windowed fits")
fig.tight_layout()
fig.savefig(here / "Run1_fits.png", dpi=180)
