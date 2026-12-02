"""
Fit the muon lifetime from a two-paddle decay spectrum.

Setup (Coan, Liu & Ye, Am. J. Phys. 74, 161 (2006); FAST, arXiv:0707.3904):
  start = muon pulse (muon stops in a paddle), stop = the decay electron's pulse a few us later.
  The start-stop times follow   N(t) = A exp(-t/tau) + B
  B is the flat background of random (accidental) stops.

Method: binned Poisson maximum likelihood with the model integrated over each bin (correct even when bins are
wide compared with tau or counts are small), fitted from t_min (to drop prompt pulses, through-going
muons and PMT afterpulses) to t_max. Error on tau from the profile likelihood (delta(-2 ln L) = 1).

Input CSV, either
  3 columns: bin_low, bin_high, counts      (e.g. simulations/mc_lifetime/data/decay_h50.csv, in ns)
  2 columns: channel_or_volts, counts       (MCA export; give --scale ns per unit and --offset ns)

Examples:
  python3 fit_muon_decay.py ../../simulations/mc_lifetime/data/decay_h50.csv
  python3 fit_muon_decay.py run.csv --scale 877 --offset -200 --tmin 100 --tmax 15000
"""
import argparse
import os

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAU_FREE = 2196.98      # ns, free mu+ (PDG)


def load(path, scale, offset):
    d = np.genfromtxt(path, delimiter=",", skip_header=0)
    if np.isnan(d[0]).any():
        d = d[1:]
    if d.shape[1] >= 3:
        lo, hi, n = d[:, 0], d[:, 1], d[:, 2]
    else:
        x, n = d[:, 0], d[:, 1]
        w = np.median(np.diff(x))
        lo, hi = x - w / 2, x + w / 2
    return lo * scale + offset, hi * scale + offset, n


def nll_profiled(tau, lo, hi, n):
    """-ln L at fixed tau, with A and B (both >= 0) fitted. Returns (nll, A, B)."""
    t0 = lo[0]
    e = tau * (np.exp(-(lo - t0) / tau) - np.exp(-(hi - t0) / tau))   # integral of exp(-(t-t0)/tau) per bin
    wdt = hi - lo

    def f(q):
        a, b = np.exp(q)
        m = a * e + b * wdt
        return np.sum(m - n * np.log(m))

    q0 = np.log([max(n[:5].mean() / e[:5].mean(), 1e-6), max(n[-20:].mean() / wdt[-20:].mean(), 1e-6)])
    r = minimize(f, q0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-9, "maxiter": 4000})
    a, b = np.exp(r.x)
    return r.fun, a, b, e, wdt


def fit(lo, hi, n):
    g = lambda tau: nll_profiled(tau, lo, hi, n)[0]
    span = hi[-1] - lo[0]
    r = minimize_scalar(g, bounds=(span / 1000, 5 * span), method="bounded", options={"xatol": 1e-3})
    tau = r.x
    nll0, a, b, e, wdt = nll_profiled(tau, lo, hi, n)
    lim = lambda s: g(s) - nll0 - 0.5
    try:
        t_lo = brentq(lim, span / 1000, tau)
    except ValueError:
        t_lo = np.nan
    try:
        t_hi = brentq(lim, tau, 20 * span)
    except ValueError:
        t_hi = np.nan
    m = a * e + b * wdt
    dev = 2 * np.sum(m - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1) / m), 0))
    ndf = len(n) - 3
    return dict(tau=tau, lo=tau - t_lo, hi=t_hi - tau, A=a, B=b, model=m, dev=dev, ndf=ndf,
                p=chi2.sf(dev, ndf), n_signal=a * e.sum(), n_bkg=b * wdt.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--scale", type=float, default=1.0, help="ns per unit of the time column")
    ap.add_argument("--offset", type=float, default=0.0, help="ns added after scaling (e.g. -cable delay)")
    ap.add_argument("--tmin", type=float, default=100.0, help="start of fit window, ns")
    ap.add_argument("--tmax", type=float, default=np.inf, help="end of fit window, ns")
    ap.add_argument("--rebin", type=int, default=1, help="merge this many bins before fitting")
    ap.add_argument("--out", default=None, help="output png (default: next to this script)")
    a = ap.parse_args()

    lo, hi, n = load(a.csv, a.scale, a.offset)
    if a.rebin > 1:
        k = len(n) // a.rebin * a.rebin
        lo, hi, n = lo[:k:a.rebin], hi[a.rebin - 1:k:a.rebin], n[:k].reshape(-1, a.rebin).sum(1)
    sel = (lo >= a.tmin) & (hi <= a.tmax)
    lo, hi, n = lo[sel], hi[sel], n[sel]
    r = fit(lo, hi, n)
    err = 0.5 * (r["lo"] + r["hi"])

    print(f"file        {a.csv}")
    print(f"window      {lo[0]:.0f} - {hi[-1]:.0f} ns, {len(n)} bins, {n.sum():.0f} counts")
    print(f"tau         {r['tau']:.1f} -{r['lo']:.1f} +{r['hi']:.1f} ns   ({r['tau']/1000:.3f} ± {err/1000:.3f} us)")
    print(f"decays      {r['n_signal']:.0f}   background {r['n_bkg']:.0f} ({r['B']:.4g} per ns)")
    print(f"deviance    {r['dev']:.1f} / {r['ndf']}   p = {r['p']:.3f}")
    print(f"vs free mu+ {(r['tau'] - TAU_FREE) / err:+.2f} sigma   "
          "(a mu+/mu- mix in plastic is expected ~2.1 us: mu- capture on carbon shortens it)")

    c = 0.5 * (lo + hi)
    w = hi - lo
    fig, (ax, ar) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax.errorbar(c / 1000, n / w, np.sqrt(np.maximum(n, 1)) / w, fmt="o", ms=3, color="#2a78d6", label="data")
    ax.plot(c / 1000, r["model"] / w, color="k", lw=1.5,
            label=f"A e$^{{-t/\\tau}}$ + B,  τ = {r['tau']/1000:.3f} ± {err/1000:.3f} µs")
    ax.axhline(r["B"], color="#eb6834", ls="--", lw=1, label="background B")
    ax.set(yscale="log", ylabel="counts per ns", title=os.path.basename(a.csv))
    ax.legend(frameon=False)
    ar.axhline(0, color="k", lw=0.8)
    ar.plot(c / 1000, (n - r["model"]) / np.sqrt(np.maximum(r["model"], 1e-9)), "o", ms=2.5, color="#2a78d6")
    ar.set(xlabel="decay time t (µs)", ylabel="pull")
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.path.splitext(os.path.basename(a.csv))[0] + "_lifetime_fit.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
