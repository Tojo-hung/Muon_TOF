#!/usr/bin/env python3
"""Fits of the mc_lifetime simulated spectra (decay mode and TOF tail).

Model N(t) = A exp(-t/tau) + B, binned Poisson maximum likelihood with the
bin-integrated model, A,B >= 0.  A and B enter linearly, so for fixed tau they
are profiled out by a small convex 2-parameter problem; tau is then found by a
1-D minimisation.  Errors: profile likelihood (Delta(-2lnL) = 1, Minos-like,
averaged half-width quoted) for the real fits, parabolic profile curvature for
the pseudo-experiments (speed).
Run:  python3 fit.py     (about 5-10 min)
"""
import os
for _v in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PLOTS = os.path.join(HERE, "plots")
RES = os.path.join(HERE, "results")
os.makedirs(PLOTS, exist_ok=True)
os.makedirs(RES, exist_ok=True)

HS = [50, 75, 100, 125, 150, 200, 250, 300, 350, 400]
TAU0 = 2196.98
TAUM = 2026.3
RATIO = 1.25            # mu+/mu-
PE = TAUM / TAU0        # mu- electron probability 0.922
TAU_REAL_TOF = 3.30
FIT_LO, FIT_HI = 100.0, 20000.0
DATA_C, FIT_C = "#52514e", "#2a78d6"
RNG = np.random.default_rng(12345)

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11,
    "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 180, "figure.dpi": 100, "savefig.bbox": "tight",
})


# ----------------------------------------------------------------- reference
def two_comp_shape(lo, hi):
    """Expected counts per unit (N+ + N-) normalisation for the mu+/mu- mixture.
    mu+: (1/tau0) exp(-t/tau0);  mu-: (1/tau0) exp(-t/tauM) (decay branch only)."""
    wp, wm = RATIO / (1 + RATIO), 1 / (1 + RATIO)
    f = lambda tau: tau * (np.exp(-lo / tau) - np.exp(-hi / tau))
    return (wp * f(TAU0) + wm * f(TAUM)) / TAU0


REF_WEIGHTED = (RATIO * TAU0 + PE * TAUM) / (RATIO + PE)   # decay-electron weighted mean


# ----------------------------------------------------------------- fit engine
def _exp_int(lo, hi, tau):
    return tau * (np.exp(-lo / tau) - np.exp(-hi / tau))


def nll_AB(n, e, w, x0=None):
    """Minimise sum(mu - n ln mu), mu = A e + B w, A,B >= 0 (e,w given)."""
    n = np.asarray(n, float)
    sc_e, sc_w = max(e.sum(), 1e-12), w.sum()
    ntot = n.sum()
    ee, ww = e / sc_e, w / sc_w          # unit-normalised shapes
    def f(p):
        a, b = p
        mu = a * ee + b * ww + 1e-300
        val = mu.sum() - (n * np.log(mu)).sum()
        g = np.array([ee.sum() - (n * ee / mu).sum(), ww.sum() - (n * ww / mu).sum()])
        return val, g
    best = None
    starts = [(0.5 * ntot, 0.5 * ntot), (ntot, 1e-3 * ntot + 1e-3), (1e-3 * ntot + 1e-3, ntot)]
    for s in starts:
        r = minimize(f, s, jac=True, method="L-BFGS-B", bounds=[(0, None), (0, None)],
                     options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 200})
        if best is None or r.fun < best.fun:
            best = r
    a, b = best.x
    return best.fun, a / sc_e, b / sc_w


def sat_term(n):
    n = np.asarray(n, float)
    nz = n > 0
    return -(n[nz] * np.log(n[nz])).sum()      # -sum n ln n  (L at mu = n minus the sum mu=sum n piece)


def deviance(n, mu):
    n = np.asarray(n, float)
    nz = n > 0
    d = (mu - n).sum() + (n[nz] * np.log(n[nz] / mu[nz])).sum()
    return 2 * d


class Spec:
    """Binned spectrum with bins [lo,hi) used in a fit."""
    def __init__(self, lo, hi, n):
        self.lo, self.hi, self.n = np.asarray(lo, float), np.asarray(hi, float), np.asarray(n, float)
        self.w = self.hi - self.lo
        self.t0 = self.lo[0]

    def prof(self, tau):
        """-lnL (up to const) and A,B at fixed tau.  A is amplitude at t=t0 ... per ns at t = 0."""
        e = _exp_int(self.lo, self.hi, tau)
        return nll_AB(self.n, e, self.w)


def fit_tau(specs, bounds, tau_fixed=None, errors="minos"):
    """Fit shared tau over a list of Specs (A,B separate).  Returns dict."""
    def prof(tau):
        return sum(s.prof(tau)[0] for s in specs)
    if tau_fixed is None:
        # coarse scan (log grid) then bounded refine, to avoid local flat regions
        grid = np.geomspace(bounds[0], bounds[1], 40)
        vals = np.array([prof(t) for t in grid])
        k = int(vals.argmin())
        lo_b, hi_b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        r = minimize_scalar(prof, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-6 * hi_b})
        tau, fmin = r.x, r.fun
        at_edge = (k == 0) or (k == len(grid) - 1)
    else:
        tau, fmin, at_edge = tau_fixed, prof(tau_fixed), False
    AB = [s.prof(tau)[1:] for s in specs]
    mu_all = [A * _exp_int(s.lo, s.hi, tau) + B * s.w for s, (A, B) in zip(specs, AB)]
    dev = sum(deviance(s.n, m) for s, m in zip(specs, mu_all))
    npar = 2 * len(specs) + (0 if tau_fixed is not None else 1)
    nbin = sum(len(s.n) for s in specs)
    ndf = nbin - npar
    out = dict(tau=tau, A=[a for a, b in AB], B=[b for a, b in AB], dev=dev, ndf=ndf,
               p=chi2.sf(dev, ndf) if ndf > 0 else np.nan, at_edge=at_edge,
               nll=fmin, mu=mu_all, err=np.nan, err_lo=np.nan, err_hi=np.nan)
    if tau_fixed is not None:
        return out
    # profile-likelihood errors: Delta(2 lnL) = 1
    g = lambda t: 2 * (prof(t) - fmin) - 1.0
    if errors == "minos":
        try:
            # upper
            t = tau * 1.05
            while g(t) < 0 and t < bounds[1]:
                t *= 1.3
            hi = brentq(g, tau, t, xtol=1e-4) if g(t) >= 0 else np.inf
            t = tau / 1.05
            while g(t) < 0 and t > bounds[0]:
                t /= 1.3
            lo = brentq(g, t, tau, xtol=1e-4) if g(t) >= 0 else 0.0
            out.update(err_lo=tau - lo, err_hi=hi - tau)
            out["err"] = 0.5 * (out["err_lo"] + out["err_hi"]) if np.isfinite(hi) else np.nan
        except Exception:
            pass
    else:   # parabolic profile curvature
        d = 0.03 * tau
        for _ in range(3):
            c = (prof(tau + d) + prof(tau - d) - 2 * fmin) * 2 / d ** 2   # = 2/sigma^2 for a parabola
            if c > 0:
                d = np.sqrt(2.0 / c) * 0.7
        c = (prof(tau + d) + prof(tau - d) - 2 * fmin) * 2 / d ** 2
        out["err"] = np.sqrt(2.0 / c) if c > 0 else np.nan
    return out


def decay_specs(h, lo=FIT_LO, hi=FIT_HI):
    d = np.loadtxt(os.path.join(DATA, f"decay_h{h}.csv"), delimiter=",", skiprows=1)
    m = (d[:, 0] >= lo) & (d[:, 1] <= hi)
    return Spec(d[m, 0], d[m, 1], d[m, 2]), d


# ----------------------------------------------------------------- Asimov reference
def asimov_reference(lo=FIT_LO, hi=FIT_HI, bw=20.0, nsig=1e5):
    """Fit the noise-free two-component expectation (no background) in the same
    window: gives what an unbiased single-exponential fit converges to."""
    edges = np.arange(lo, hi + 1e-9, bw)
    mu = nsig * two_comp_shape(edges[:-1], edges[1:])
    # fit with Asimov data (Poisson NLL, non-integer n ok)
    s = Spec(edges[:-1], edges[1:], mu)
    r = minimize_scalar(lambda t: s.prof(t)[0], bounds=(1500, 3000), method="bounded",
                        options={"xatol": 1e-6})
    return r.x


# ----------------------------------------------------------------- run
def main():
    rows = []
    ref_asi = asimov_reference()
    print(f"Reference: weighted mean tau = {REF_WEIGHTED:.2f} ns; Asimov single-exp fit of the mixture "
          f"in 0.1-20 us = {ref_asi:.2f} ns; tau0 = {TAU0}; tau- = {TAUM}")

    # ---- 1. decay fits
    per = {}
    specs = []
    print("\n=== Decay spectra, 0.1-20 us ===")
    print(" h   Ndata  tau[ns]  err_lo err_hi   B/bin    dev/ndf   p    pull  | dev(tau0)-dev  p(tau0)")
    for h in HS:
        s, _ = decay_specs(h)
        specs.append(s)
        r = fit_tau([s], (300, 3e5))
        r0 = fit_tau([s], None, tau_fixed=TAU0)
        # parametric-bootstrap p-value of deviance
        mu = r["mu"][0]
        nb = 300
        devs = []
        for _ in range(nb):
            ns = RNG.poisson(mu)
            ss = Spec(s.lo, s.hi, ns)
            rr = fit_tau([ss], (300, 3e5), errors="none")
            devs.append(rr["dev"])
        pboot = (np.sum(np.array(devs) >= r["dev"]) + 1) / (nb + 1)
        pull = (r["tau"] - REF_WEIGHTED) / r["err"] if np.isfinite(r["err"]) else np.nan
        Bbin = r["B"][0] * 20.0
        per[h] = (r, s, r0)
        ndata = s.n.sum()
        print(f"{h:4d} {ndata:6.0f} {r['tau']:8.1f} {r['err_lo']:7.1f} {r['err_hi']:7.1f} {Bbin:7.3f} "
              f"{r['dev']/r['ndf']:7.3f} {r['p']:6.3f}/{pboot:5.3f} {pull:6.2f} | {r0['dev']-r['dev']:6.2f} {r0['p']:.3f}")
        rows.append(dict(analysis="decay", h_cm=h, window="100-20000 ns", n_counts=ndata,
                         tau_ns=r["tau"], err_ns=r["err"], err_lo_ns=r["err_lo"], err_hi_ns=r["err_hi"],
                         A_per_ns=r["A"][0], B_per_bin20ns=Bbin, deviance=r["dev"], ndf=r["ndf"],
                         dev_over_ndf=r["dev"] / r["ndf"], p_chi2=r["p"], p_bootstrap=pboot,
                         reference_ns=REF_WEIGHTED, pull=pull,
                         tau0_fixed_dev_minus_free=r0["dev"] - r["dev"], tau0_fixed_p=r0["p"],
                         at_edge=r["at_edge"]))

    # ---- combined
    rc = fit_tau(specs, (300, 3e5))
    r0c = fit_tau(specs, None, tau_fixed=TAU0)
    rm = fit_tau(specs, None, tau_fixed=TAUM)
    pullc = (rc["tau"] - REF_WEIGHTED) / rc["err"]
    print(f"\nCombined: tau = {rc['tau']:.1f} -{rc['err_lo']:.1f} +{rc['err_hi']:.1f}  dev/ndf = {rc['dev']:.1f}/{rc['ndf']} "
          f"p={rc['p']:.3f} pull(ref)={pullc:.2f}; pull(Asimov)={(rc['tau']-ref_asi)/rc['err']:.2f}")
    print(f"  fixed tau0: dev = {r0c['dev']:.1f} (Delta = {r0c['dev']-rc['dev']:.2f}, sqrt={np.sqrt(max(r0c['dev']-rc['dev'],0)):.2f} sigma), p={r0c['p']:.3f}")
    print(f"  fixed tau-: dev = {rm['dev']:.1f} (Delta = {rm['dev']-rc['dev']:.2f})")
    rows.append(dict(analysis="decay_combined", h_cm="all", window="100-20000 ns",
                     n_counts=sum(s.n.sum() for s in specs), tau_ns=rc["tau"], err_ns=rc["err"],
                     err_lo_ns=rc["err_lo"], err_hi_ns=rc["err_hi"], A_per_ns=np.nan,
                     B_per_bin20ns=np.sum(rc["B"]) * 20.0, deviance=rc["dev"], ndf=rc["ndf"],
                     dev_over_ndf=rc["dev"] / rc["ndf"], p_chi2=rc["p"], p_bootstrap=np.nan,
                     reference_ns=REF_WEIGHTED, pull=pullc, tau0_fixed_dev_minus_free=r0c["dev"] - rc["dev"],
                     tau0_fixed_p=r0c["p"], at_edge=rc["at_edge"]))
    rows.append(dict(analysis="decay_combined_tau0_fixed", h_cm="all", window="100-20000 ns",
                     tau_ns=TAU0, deviance=r0c["dev"], ndf=r0c["ndf"], dev_over_ndf=r0c["dev"] / r0c["ndf"],
                     p_chi2=r0c["p"], reference_ns=REF_WEIGHTED))
    rows.append(dict(analysis="reference_asimov", tau_ns=ref_asi, reference_ns=REF_WEIGHTED))

    # ---- 2. pseudo-experiments from h=100
    print("\n=== Pseudo-experiments (h=100 shape) ===")
    s100, r100 = per[100][1], per[100][0]
    lo, hi = s100.lo, s100.hi
    shape = two_comp_shape(lo, hi)
    nsig_fit = r100["mu"][0].sum() - r100["B"][0] * s100.w.sum()
    # signal scale: total fitted signal counts in window (A-part) distributed with the 2-component shape
    sig_scale = max(nsig_fit, 1.0) / shape.sum()
    mu_gen = sig_scale * shape + r100["B"][0] * s100.w
    print(f"  generating model: signal {nsig_fit:.1f}, background {r100['B'][0]*s100.w.sum():.1f}, total {mu_gen.sum():.1f}")
    pe_out = {}
    for label, f in (("1x", 1.0), ("10x", 10.0)):
        npe = 2000 if label == "1x" else 1000
        mu = mu_gen * f
        taus, errs = [], []
        nedge = 0
        for _ in range(npe):
            ns = RNG.poisson(mu)
            r = fit_tau([Spec(lo, hi, ns)], (300, 3e5), errors="para")
            if r["at_edge"] or not np.isfinite(r["err"]):
                nedge += 1
                continue
            taus.append(r["tau"]); errs.append(r["err"])
        taus, errs = np.array(taus), np.array(errs)
        pulls = (taus - ref_asi) / errs
        pe_out[label] = dict(taus=taus, errs=errs, pulls=pulls, nedge=nedge, npe=npe)
        print(f"  {label}: N={npe} (failed/edge {nedge}) mean tau = {taus.mean():.1f} +- {taus.std(ddof=1)/np.sqrt(len(taus)):.1f}; "
              f"std tau = {taus.std(ddof=1):.1f}; median = {np.median(taus):.1f}; mean err = {errs.mean():.1f}; "
              f"bias vs Asimov ref {taus.mean()-ref_asi:+.1f}, vs weighted ref {taus.mean()-REF_WEIGHTED:+.1f}; "
              f"pull mean = {pulls.mean():+.3f}, sigma = {pulls.std(ddof=1):.3f}; "
              f"68% coverage = {np.mean(np.abs(pulls)<1):.3f}")
        rows.append(dict(analysis=f"pseudoexp_{label}", h_cm=100, n_counts=mu.sum(), tau_ns=taus.mean(),
                         err_ns=taus.std(ddof=1), reference_ns=ref_asi, pull=pulls.mean(),
                         dev_over_ndf=pulls.std(ddof=1), at_edge=nedge))

    # ---- 3. TOF fits
    print("\n=== TOF tails ===")
    tof = {}
    print(" h  peak   tail tau[ns] (err_lo/hi)  dev/ndf  p | delayed tau  (err_lo/hi) edge  N_delayed  B/bin")
    for h in HS:
        d = np.loadtxt(os.path.join(DATA, f"tof_h{h}.csv"), delimiter=",", skiprows=1)
        ctr = 0.5 * (d[:, 0] + d[:, 1])
        k = int(d[:, 2].argmax())
        peak = ctr[k]
        # tail window: peak+5 .. peak+41 (bin centres)
        m = (ctr >= peak + 5) & (ctr <= peak + 41)
        st = Spec(d[m, 0], d[m, 1], d[m, 2])
        rt = fit_tau([st], (0.3, 200.0))
        # delayed: peak+50 .. end
        m2 = ctr >= peak + 50
        sd = Spec(d[m2, 0], d[m2, 1], d[m2, 2])
        rd = fit_tau([sd], (1.0, 1e5))
        tof[h] = (peak, st, rt, sd, rd, d)
        print(f"{h:4d} {peak:7.2f} {rt['tau']:7.2f} ({rt['err_lo']:.3f}/{rt['err_hi']:.3f}) {rt['dev']/rt['ndf']:6.2f} {rt['p']:.3f} | "
              f"{rd['tau']:9.1f} ({rd['err_lo']:.1f}/{rd['err_hi']:.1f}) {rd['at_edge']} {sd.n.sum():5.0f} {rd['B'][0]*0.877:.4f}")
        rows.append(dict(analysis="tof_tail", h_cm=h, window=f"peak+5..+41 ns (peak {peak:.2f})",
                         n_counts=st.n.sum(), tau_ns=rt["tau"], err_ns=rt["err"], err_lo_ns=rt["err_lo"],
                         err_hi_ns=rt["err_hi"], A_per_ns=rt["A"][0], B_per_bin20ns=rt["B"][0] * 0.877,
                         deviance=rt["dev"], ndf=rt["ndf"], dev_over_ndf=rt["dev"] / rt["ndf"], p_chi2=rt["p"],
                         at_edge=rt["at_edge"]))
        rows.append(dict(analysis="tof_delayed", h_cm=h, window=f"peak+50..end ns",
                         n_counts=sd.n.sum(), tau_ns=rd["tau"], err_ns=rd["err"], err_lo_ns=rd["err_lo"],
                         err_hi_ns=rd["err_hi"], A_per_ns=rd["A"][0], B_per_bin20ns=rd["B"][0] * 0.877,
                         deviance=rd["dev"], ndf=rd["ndf"], dev_over_ndf=rd["dev"] / rd["ndf"], p_chi2=rd["p"],
                         at_edge=rd["at_edge"]))

    # ---- write csv
    import csv
    keys = ["analysis", "h_cm", "window", "n_counts", "tau_ns", "err_ns", "err_lo_ns", "err_hi_ns", "A_per_ns",
            "B_per_bin20ns", "deviance", "ndf", "dev_over_ndf", "p_chi2", "p_bootstrap", "reference_ns", "pull",
            "tau0_fixed_dev_minus_free", "tau0_fixed_p", "at_edge"]
    with open(os.path.join(RES, "fit_results.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in keys})
    print("\n(B_per_bin20ns column = background counts per bin: 20 ns bins for decay, 0.877 ns for TOF; "
          "for pseudoexp rows: tau_ns=mean, err_ns=std, pull=mean pull, dev_over_ndf=pull sigma)")

    # ---- plots
    # (a) small multiples
    fig, axs = plt.subplots(2, 5, figsize=(14, 5.6), sharex=True)
    tt = np.linspace(100, 20000, 400)
    for ax, h in zip(axs.ravel(), HS):
        r, s, _ = per[h]
        c = 0.5 * (s.lo + s.hi)
        # rebin to 1 us for display of data (fits are done in 20 ns bins); show counts per 20 ns
        nb = 25
        nn = s.n[: len(s.n) // nb * nb].reshape(-1, nb).sum(1)
        cc = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        wd = s.w[0] * nb
        err = np.sqrt(np.maximum(nn, 0))
        ax.errorbar(cc / 1000, nn, yerr=err, fmt="o", ms=3.2, color=DATA_C, elinewidth=0.9, capsize=0)
        A, B = r["A"][0], r["B"][0]
        # integrated model per display bin
        edges = np.arange(s.lo[0], s.lo[0] + len(nn) * wd + 1, wd)
        mu = A * _exp_int(edges[:-1], edges[1:], r["tau"]) + B * wd
        xx = np.repeat(edges / 1000, 2)[1:-1]
        ax.plot(cc / 1000, mu, "-", color=FIT_C, lw=1.8)
        ax.set_yscale("log")
        ax.set_ylim(0.3, max(nn.max() * 3, 5))
        ax.set_title(f"h = {h} cm", fontsize=11)
        ax.text(0.97, 0.93, rf"$\tau$ = {r['tau']:.0f} ns", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=FIT_C)
    for ax in axs[1]:
        ax.set_xlabel(r"$t$ ($\mu$s)")
    for ax in axs[:, 0]:
        ax.set_ylabel("counts / 0.5 $\\mu$s")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "fit_decay_multiples.png"))
    plt.close(fig)

    # (b) tau vs h
    fig, ax = plt.subplots(figsize=(7, 4.4))
    xs = np.arange(len(HS))
    tv = np.array([per[h][0]["tau"] for h in HS])
    el = np.array([per[h][0]["err_lo"] for h in HS]); eh = np.array([per[h][0]["err_hi"] for h in HS])
    eh = np.where(np.isfinite(eh), eh, 0)
    ax.axhspan(rc["tau"] - rc["err_lo"], rc["tau"] + rc["err_hi"], color=FIT_C, alpha=0.18, lw=0,
               label=f"combined fit: {rc['tau']:.0f} $\\pm$ {rc['err']:.0f} ns")
    ax.axhline(rc["tau"], color=FIT_C, lw=1)
    ax.axhline(REF_WEIGHTED, color="#c23b3b", ls="--", lw=1.4, label=f"reference (mixture): {REF_WEIGHTED:.0f} ns")
    ax.axhline(TAU0, color="#7a7a7a", ls=":", lw=1.4, label=f"$\\tau_0$ = {TAU0:.0f} ns")
    ax.errorbar(xs, tv, yerr=[el, eh], fmt="o", color=DATA_C, ms=5, capsize=3, elinewidth=1.2)
    ax.set_xticks(xs); ax.set_xticklabels(HS)
    ax.set_xlabel("paddle separation $h$ (cm)")
    ax.set_ylabel(r"fitted $\tau$ (ns)")
    ax.legend(frameon=False, loc="upper right", ncol=1)
    ax.set_ylim(min(tv - el).clip(0) * 0.95, max(tv + eh) * 1.12 + 0)
    fig.savefig(os.path.join(PLOTS, "fit_tau_vs_h.png"))
    plt.close(fig)

    # (c) pulls
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, lab, title in zip(axs, ("1x", "10x"), ("Run-1 statistics", "10x live time")):
        p = pe_out[lab]["pulls"]
        bins = np.linspace(-4.5, 4.5, 37)
        ax.hist(p, bins=bins, color="#9aa5b1", edgecolor="white", density=True)
        x = np.linspace(-4.5, 4.5, 300)
        ax.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=FIT_C, lw=2, label="unit normal")
        ax.set_xlabel(r"pull = ($\tau$ $-$ $\tau_{\rm true\,fit}$) / $\sigma_\tau$")
        ax.set_title(f"{title}: mean {p.mean():+.2f}, $\\sigma$ = {p.std(ddof=1):.2f}\n({len(p)} pseudo-experiments)", fontsize=10)
        ax.legend(frameon=False)
    axs[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "fit_pull_hist.png"))
    plt.close(fig)

    # (d) TOF tail tau vs h
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tt_ = np.array([tof[h][2]["tau"] for h in HS])
    ee_ = np.array([[tof[h][2]["err_lo"] for h in HS], [tof[h][2]["err_hi"] for h in HS]])
    ee_ = np.nan_to_num(ee_)
    ax.errorbar(xs, tt_, yerr=ee_, fmt="o", color=DATA_C, ms=5, capsize=3, label="late-tail fit (simulation)")
    ax.axhline(TAU_REAL_TOF, color="#c23b3b", ls="--", lw=1.4, label=f"real Run 1: {TAU_REAL_TOF:.2f} ns")
    ax.set_xticks(xs); ax.set_xticklabels(HS)
    ax.set_xlabel("paddle separation $h$ (cm)")
    ax.set_ylabel(r"tail-fit $\tau$ (ns)")
    ax.set_ylim(0, max(tt_.max() * 1.4, 5))
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(os.path.join(PLOTS, "fit_tof_tail_tau_vs_h.png"))
    plt.close(fig)

    # (e) example TOF h=100
    peak, st, rt, sd, rd, d = tof[100]
    ctr = 0.5 * (d[:, 0] + d[:, 1])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.errorbar(ctr - peak, d[:, 2], yerr=np.sqrt(d[:, 2]), fmt="o", ms=3.2, color=DATA_C, elinewidth=0.8,
                capsize=0, label="simulated spectrum, $h$ = 100 cm")
    cs = 0.5 * (st.lo + st.hi)
    xm = np.linspace(st.lo[0], st.hi[-1], 200)
    A, B = rt["A"][0], rt["B"][0]
    ax.plot(xm - peak, (A * np.exp(-xm / rt["tau"]) + B) * 0.877, color=FIT_C, lw=2,
            label=rf"tail fit: $\tau$ = {rt['tau']:.2f} ns")
    ax.axvspan(5, 41, color=FIT_C, alpha=0.08, lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.3, 2e5)
    ax.set_xlim(-25, 100)
    ax.set_xlabel("time relative to peak (ns)")
    ax.set_ylabel("counts / 0.877 ns")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(os.path.join(PLOTS, "fit_tof_example_h100.png"))
    plt.close(fig)
    print("plots written to", PLOTS)


if __name__ == "__main__":
    main()
