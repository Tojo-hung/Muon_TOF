"""Measure the delay D of the "200 ns" cable with the ORTEC 462 calibrator, with full error propagation.

Inputs
  ../no_delay_cable/pXXX_rYYY_10s.csv : calibrator straight into the TAC (period XXX, range YYY in 0.01 us)
  cabletest_10ns.csv                  : calibrator, cable in the STOP line, period 10 ns
  cabletest_40ns.csv                  : same, period 40 ns, recorded WITHOUT clearing the MCA after the
                                        10 ns run, so it holds 10 ns + 40 ns counts. 40 ns alone = 40ns - 10ns.
  cabletest_220ns.csv                 : same, period 20 ns ("220" = 200 ns cable + 20 ns period)

Model (one TAC, one gain, start-stop interval t at the TAC inputs):
  no cable : V = a (k P)     + b
  cable    : V = a (k P + D) + b
Any skew between the calibrator start and stop leads is common to both and is absorbed in b, so D is the
delay added by the cable alone.

Outputs: plots/delay_cable_*.png, delay_cable_peaks.csv, delay_cable_results.txt (numbers used in the report).
"""
from pathlib import Path
import json
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, curve_fit
from scipy.stats import chi2 as chi2dist

here = Path(__file__).resolve().parent
nocab = here.parent / "no_delay_cable"
run1 = here.parents[1] / "data" / "run1" / "Run1_1m_30-11-2026.csv"
out = here / "plots"
out.mkdir(exist_ok=True)
W = 0.02            # MCA bin width (V)
LIN_MAX = 360.0     # ns, TAC linear up to here (from the no-cable residuals)
GUESS_A, GUESS_B = 0.02278, -0.51
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def peaks(v, n):
    """Groups of non-empty bins (gaps of at most one empty bin). For each: centroid c, its
    statistical error, counts N.  Each count is an event whose true voltage is somewhere in its bin:
    var(single event) = (spread of bin centres)^2 + W^2/12, and the mean of N events has var/N."""
    idx = np.flatnonzero(n > 0)
    res = []
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1):
        N = n[g].sum()
        c = np.average(v[g], weights=n[g])
        s2 = np.average((v[g] - c) ** 2, weights=n[g])
        res.append((c, np.sqrt((s2 + W ** 2 / 12) / N), N))
    return res


# ---------------------------------------------------------------- 1. no-cable peaks
rows = []  # source, cable(0/1), period, k, t_cal = kP, V, sigma_V, N
for f in sorted(nocab.glob("p*_r*.csv")):
    P = int(re.match(r"p(\d+)_r", f.stem).group(1)) * 10
    v, n = np.loadtxt(f, delimiter=",", unpack=True)
    for c, e, N in peaks(v, n):
        k = int(round((c - GUESS_B) / GUESS_A / P))
        rows.append((f.stem, 0, P, k, k * P, c, e, N))

# ---------------------------------------------------------------- 2. cable spectra, unpack the 40 ns file
v, n10 = np.loadtxt(here / "cabletest_10ns.csv", delimiter=",", unpack=True)
_, n40raw = np.loadtxt(here / "cabletest_40ns.csv", delimiter=",", unpack=True)
_, n20 = np.loadtxt(here / "cabletest_220ns.csv", delimiter=",", unpack=True)
n40 = n40raw - n10
assert (n40 >= 0).all(), "40 ns file is not 10 ns + extra counts"
same = (n40 == 0) & (n10 > 0)
say("DATA CHECK")
say(f"  cabletest_40ns - cabletest_10ns >= 0 in every bin; {same.sum()} of {(n10 > 0).sum()} non-empty "
    f"10 ns bins are unchanged -> 40 ns file is cumulative")
say(f"  counts: 10 ns {n10.sum():.0f}, 40 ns alone {n40.sum():.0f}, 20 ns ('220ns') {n20.sum():.0f}")
cable_sets = [("cable_10ns", 10, n10), ("cable_20ns", 20, n20), ("cable_40ns", 40, n40)]
cpk = {name: peaks(v, n) for name, P, n in cable_sets}
for name, P, _ in cable_sets:
    c = np.array([p[0] for p in cpk[name]])
    say(f"  {name}: {len(c)} peaks, first {c[0]:.4f} V, mean spacing {np.diff(c).mean():.4f} V "
        f"= {np.diff(c).mean() / GUESS_A:.2f} ns")

# ---------------------------------------------------------------- 3. no-cable calibration (as in calibrate_tac.py)
R = np.array([r[4:7] for r in rows], float)  # t, V, sV
lin0 = R[:, 0] <= LIN_MAX
(a0, b0), cov0 = np.polyfit(R[lin0, 0], R[lin0, 1], 1, cov=True)
say()
say("NO-CABLE CALIBRATION (unweighted, peaks <= 360 ns, same as calibrate_tac.py)")
say(f"  a = {a0 * 1e3:.4f} mV/ns, b = {b0:.4f} V, bin = {W / a0:.4f} ns")

# ---------------------------------------------------------------- 4. which multiple k is the first cable peak?
# T'_first(P) = D + k0 P.  Fit across the three periods: slope = k0, intercept = D.
Pf = np.array([P for _, P, _ in cable_sets], float)
Vf = np.array([cpk[name][0][0] for name, _, _ in cable_sets])
sVf = np.array([cpk[name][0][1] for name, _, _ in cable_sets])
Tf = (Vf - b0) / a0
(k0, D0), ck = np.polyfit(Pf, Tf, 1, cov=True)
say()
say("FIRST-PEAK TEST (which k is the lowest cable peak?)")
for P, V_, T in zip(Pf, Vf, Tf):
    say(f"  P = {P:3.0f} ns: first peak {V_:.4f} V -> {T:.2f} ns")
say(f"  T_first = D + k0 P  ->  k0 = {k0:.3f} +/- {np.sqrt(ck[0, 0]):.3f},  D = {D0:.2f} +/- {np.sqrt(ck[1, 1]):.2f} ns")
say(f"  k0 = 1: the calibrator's first stop is one period after the start (k = 0 would need k0 = 0).")

# Peaks are numbered k = 1, 2, 3 ... in order. Rounding (T' - D)/P would mislabel the 10 ns comb above
# ~400 ns, where the TAC non-linearity reaches half a period, so check instead that no peak is missing.
for name, P, _ in cable_sets:
    c = np.array([p[0] for p in cpk[name]])
    gap = np.diff(c) / (a0 * P)
    assert ((gap > 0.7) & (gap < 1.3)).all(), f"missing or extra peak in {name}"
    for k, (c, e, N) in enumerate(cpk[name], start=1):
        rows.append((name, 1, P, k, k * P, c, e, N))
src = [r[0] for r in rows]
cab = np.array([r[1] for r in rows], float)
P_ = np.array([r[2] for r in rows], float)
k_ = np.array([r[3] for r in rows], int)
t_cal = np.array([r[4] for r in rows], float)
V = np.array([r[5] for r in rows])
sV = np.array([r[6] for r in rows])
Ncnt = np.array([r[7] for r in rows])
for name, P, _ in cable_sets:
    m = np.array([s == name for s in src])
    assert len(set(k_[m])) == m.sum() and (np.diff(k_[m]) == 1).all(), f"k labels not consecutive in {name}"

# ---------------------------------------------------------------- 5. global fit  V = a (kP + D c) + b
# Linear in (a, b, e = a D).  Weighted least squares with sigma_i^2 = sigma_stat,i^2 + s_extra^2,
# s_extra chosen so chi2/ndf = 1 (it stands for the TAC/MCA differential non-linearity seen as the
# 0.26 ns residual scatter, which is far larger than the counting errors).
t_true_guess = t_cal + D0 * cab
use = t_true_guess <= LIN_MAX
X = np.column_stack([t_cal, np.ones_like(t_cal), cab])


def wls(m, s_extra):
    w = 1 / (sV[m] ** 2 + s_extra ** 2)
    A = X[m] * np.sqrt(w)[:, None]
    y = V[m] * np.sqrt(w)
    cov = np.linalg.inv(A.T @ A)
    p = cov @ A.T @ y
    chi2 = np.sum(w * (V[m] - X[m] @ p) ** 2)
    return p, cov, chi2


ndf = use.sum() - 3
p_stat, cov_stat, chi2_stat = wls(use, 0.0)
s_extra = brentq(lambda s: wls(use, s)[2] - ndf, 1e-6, 0.1)
p, cov, chi2 = wls(use, s_extra)
a, b, e = p


def D_and_err(p, cov):
    a, b, e = p
    J = np.array([-e / a ** 2, 0.0, 1 / a])     # dD/d(a, b, e)
    return e / a, np.sqrt(J @ cov @ J)


D, sD = D_and_err(p, cov)
Ds, sDs = D_and_err(p_stat, cov_stat)
sa, sb = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
# covariance of (a, b, D) for later propagation
Jfull = np.array([[1, 0, 0], [0, 1, 0], [-e / a ** 2, 0, 1 / a]])
covD = Jfull @ cov @ Jfull.T
corr = covD / np.sqrt(np.outer(np.diag(covD), np.diag(covD)))
say()
say(f"GLOBAL FIT (no-cable + cable peaks with true interval <= {LIN_MAX:.0f} ns: "
    f"{int((use & (cab == 0)).sum())} + {int((use & (cab == 1)).sum())} = {use.sum()} peaks, ndf = {ndf})")
say(f"  counting errors only : chi2/ndf = {chi2_stat:.0f}/{ndf} = {chi2_stat / ndf:.1f}  "
    f"(p = {chi2dist.sf(chi2_stat, ndf):.1e}) -> D = {Ds:.3f} +/- {sDs:.3f} ns (too small)")
say(f"  extra per-peak error : s_extra = {s_extra * 1e3:.2f} mV = {s_extra / a:.3f} ns  (chi2/ndf = 1)")
say(f"  a = {a * 1e3:.4f} +/- {sa * 1e3:.4f} mV/ns")
say(f"  b = {b:.4f} +/- {sb:.4f} V")
say(f"  D = {D:.3f} +/- {sD:.3f} ns")
say(f"  correlations: r(a,b) = {corr[0, 1]:+.3f}, r(a,D) = {corr[0, 2]:+.3f}, r(b,D) = {corr[1, 2]:+.3f}")
say(f"  inverse: t(ns) = {1 / a:.3f} V + {-b / a:.2f};  bin = {W / a:.4f} +/- {W * sa / a ** 2:.4f} ns")
res_ns = (V - X @ p) / a

# ---------------------------------------------------------------- 6. cross-checks
say()
say("CROSS-CHECKS")
# 6a. each cable comb on its own, with the no-cable calibration fixed
for name, P, _ in cable_sets:
    m = np.array([s == name for s in src]) & use
    Dj = (V[m] - b0) / a0 - t_cal[m]
    say(f"  {name}: {m.sum():2d} peaks <= 360 ns, D = {Dj.mean():.2f} ns, spread {Dj.std(ddof=1):.2f} ns, "
        f"error of mean {Dj.std(ddof=1) / np.sqrt(m.sum()):.2f} ns")
# 6b. TAC gain on the cable-test day: slope of the cable combs alone
mc = (cab == 1) & use
Xc = np.column_stack([t_cal[mc], np.ones(mc.sum())])
pc, rc, *_ = np.linalg.lstsq(Xc, V[mc], rcond=None)
covc = np.linalg.inv(Xc.T @ Xc) * np.sum((V[mc] - Xc @ pc) ** 2) / (mc.sum() - 2)
say(f"  gain from cable combs alone: {pc[0] * 1e3:.4f} +/- {np.sqrt(covc[0, 0]) * 1e3:.4f} mV/ns "
    f"(no-cable runs: {a0 * 1e3:.4f}); difference {(pc[0] - a0) / a0 * 100:+.2f}%")
# 6c. local interpolation on the no-cable 10 ns comb: uses ALL cable peaks, no linearity assumption
ref = np.array([s == "p001_r256_10s" for s in src])
tr, Vr, sr = t_cal[ref], V[ref], sV[ref]
Dloc, sloc, tloc = [], [], []
for i in np.flatnonzero(cab == 1):
    j = np.searchsorted(Vr, V[i])
    if j == 0 or j == len(Vr):
        continue
    f = (V[i] - Vr[j - 1]) / (Vr[j] - Vr[j - 1])
    T = tr[j - 1] + f * (tr[j] - tr[j - 1])
    dT = (tr[j] - tr[j - 1]) / (Vr[j] - Vr[j - 1])
    # dT/dV_cable = dT; dT/dV_lo = dT (f - 1); dT/dV_hi = -dT f
    s = dT * np.sqrt(sV[i] ** 2 + ((1 - f) * sr[j - 1]) ** 2 + (f * sr[j]) ** 2)
    Dloc.append(T - t_cal[i]); sloc.append(s); tloc.append(T)
Dloc, sloc, tloc = map(np.array, (Dloc, sloc, tloc))
lo = tloc <= LIN_MAX
for lab, m in [("<= 360 ns", lo), ("> 360 ns", ~lo), ("all", np.ones_like(lo))]:
    say(f"  interpolation on p001_r256 comb, {lab:9s}: {m.sum():2d} peaks, D = {Dloc[m].mean():.2f} ns, "
        f"spread {Dloc[m].std(ddof=1):.2f} ns, error of mean {Dloc[m].std(ddof=1) / np.sqrt(m.sum()):.2f} ns, "
        f"typical counting error {np.median(sloc[m]):.2f} ns")
lin_only = (V[(cab == 1) & ~use] - b) / a - t_cal[(cab == 1) & ~use]
say(f"  linear calibration applied above 360 ns would give D = {lin_only.mean():.1f} ns "
    f"(biased by TAC non-linearity; do not use)")
# 6d. stability of D against the linear-range cut
for cut in (300, 330, 360):
    m = t_cal + D0 * cab <= cut
    pp, cc, c2 = wls(m, s_extra)
    dd, sdd = D_and_err(pp, cc)
    say(f"  linear-range cut {cut} ns: D = {dd:.3f} +/- {sdd:.3f} ns ({m.sum()} peaks)")
D_sys = abs(Dloc[lo].mean() - D)
say(f"  systematic (method difference, linear fit vs interpolation): {D_sys:.2f} ns")

# ---------------------------------------------------------------- 7. what it changes for Run 1
vr, nr = np.loadtxt(run1, delimiter=",", unpack=True)
g = lambda x, A, mu, sg, C: A * np.exp(-0.5 * ((x - mu) / sg) ** 2) + C
kr = (vr > 4.2) & (vr < 4.75)
pr, cr = curve_fit(g, vr[kr], nr[kr], p0=[9e3, 4.48, 0.1, 100], sigma=np.sqrt(nr[kr]), absolute_sigma=True)
c2r = np.sum(((nr[kr] - g(vr[kr], *pr)) / np.sqrt(nr[kr])) ** 2) / (kr.sum() - 4)
VR, sVR_fit = pr[1], np.sqrt(cr[1, 1])
sVR = sVR_fit * np.sqrt(c2r)  # scale by sqrt(chi2/ndf), since the Gaussian fit is poor
TR = (VR - b) / a
dTR = np.array([-(VR - b) / a ** 2, -1 / a, 0.0])  # d/d(a, b, D)
sTR = np.sqrt(dTR @ covD @ dTR + (sVR / a) ** 2)
off = TR - D
doff = np.array([-(VR - b) / a ** 2, -1 / a, -1.0])
s_off_cal = np.sqrt(doff @ covD @ doff)
s_off = np.sqrt(s_off_cal ** 2 + (sVR / a) ** 2 + D_sys ** 2)
say()
say("RUN 1 PEAK (Gaussian + constant, 4.20-4.75 V, as in data/run1)")
say(f"  V_peak = {VR:.4f} +/- {sVR_fit:.4f} V (fit), chi2/ndf = {c2r:.1f}, scaled error {sVR:.4f} V")
say(f"  interval at TAC  T = (V - b)/a = {TR:.2f} +/- {sTR:.2f} ns")
say(f"  T - D = {off:.2f} ns")
say(f"    from a, b, D (with correlations) : {s_off_cal:.2f} ns")
say(f"    from Run 1 peak position         : {sVR / a:.2f} ns")
say(f"    method systematic on D           : {D_sys:.2f} ns")
say(f"    total                            : {s_off:.2f} ns")
say(f"  old value with D = 200 ns exactly: {(VR - b0) / a0 - 200:.1f} ns")
naive = np.sqrt((sVR / a) ** 2 + (sb / a) ** 2 + ((VR - b) * sa / a ** 2) ** 2 + sD ** 2 + D_sys ** 2)
say(f"  (ignoring the correlations would give {naive:.2f} ns instead of {s_off:.2f} ns)")

# ---------------------------------------------------------------- 8. gain difference and cable-in calibration
# 8a. Same voltage window (cable peaks <= 360 ns, ~4.45-7.7 V): local slope with and without the cable.
#     Errors from the residual scatter of each fit.
def slope(t, y):
    Xs = np.column_stack([t, np.ones_like(t)])
    ps, *_ = np.linalg.lstsq(Xs, y, rcond=None)
    cs = np.linalg.inv(Xs.T @ Xs) * np.sum((y - Xs @ ps) ** 2) / (len(y) - 2)
    return ps, cs


vlo, vhi = V[mc].min() - 0.01, V[mc].max() + 0.01
mr = ref & (V > vlo) & (V < vhi)
# common-slope fit per comb (each comb its own intercept), so the 10/20/40 ns combs are not mixed
Xg = np.column_stack([t_cal[mc]] + [np.array([s == nm for s in src])[mc].astype(float) for nm, _, _ in cable_sets])
pg, *_ = np.linalg.lstsq(Xg, V[mc], rcond=None)
cg = np.linalg.inv(Xg.T @ Xg) * np.sum((V[mc] - Xg @ pg) ** 2) / (mc.sum() - Xg.shape[1])
pn, cn = slope(t_cal[mr], V[mr])
dg = pg[0] - pn[0]
sdg = np.sqrt(cg[0, 0] + cn[0, 0])
say()
say(f"GAIN IN THE SAME VOLTAGE WINDOW ({vlo:.2f}-{vhi:.2f} V)")
say(f"  no cable (p001_r256, {mr.sum()} peaks): {pn[0] * 1e3:.3f} +/- {np.sqrt(cn[0, 0]) * 1e3:.3f} mV/ns")
say(f"  cable (all combs, common slope, {mc.sum()} peaks): {pg[0] * 1e3:.3f} +/- {np.sqrt(cg[0, 0]) * 1e3:.3f} mV/ns")
say(f"  difference {dg / pn[0] * 100:+.2f}% +/- {sdg / pn[0] * 100:.2f}%  ({abs(dg) / sdg:.1f} sigma)")
say(f"  over the ~140 ns window this moves D by about {abs(dg / pn[0]) * 140:.1f} ns from one end to the other")
DT, cDT = slope(tloc[lo], Dloc[lo])
span = tloc[lo].max() - tloc[lo].min()
gain_sys = abs(DT[0]) * span / 2  # half the drift of D across the fitted window
say(f"  D(T) from interpolation (<= 360 ns): D = {DT[1] + DT[0] * 220:.2f} ns at 220 ns, slope "
    f"{DT[0] * 100:.2f} +/- {np.sqrt(cDT[0, 0]) * 100:.2f} ns per 100 ns")
say(f"  D drifts by {abs(DT[0]) * span:.2f} ns over {span:.0f} ns -> gain systematic on D: +/- {gain_sys:.2f} ns")
D_tot_sys = np.hypot(gain_sys, D_sys)
say()
say(f"RESULT  D = {D:.2f} +/- {sD:.2f} (stat) +/- {D_tot_sys:.2f} (syst) ns "
    f"[syst = gain {gain_sys:.2f} (+) method {D_sys:.2f}]; nominal 200 ns is {D - 200:.1f} ns short")

# 8b. Cable-in calibration: fit the cable combs themselves, V = a' (kP) + b''.
#     Then (V - b'')/a' = interval minus D directly: D is never needed, gain drift between days is not an issue
#     as long as the data were taken with the same settings and cable.
say()
say("CABLE-IN CALIBRATION  V = a' (kP) + b''  ->  t - D = (V - b'')/a'")
cin = {}
for lab, kmax in [("all cable peaks <= 360 ns", 360 - D), ("first peaks only, kP <= 60 ns", 60)]:
    m = (cab == 1) & (t_cal <= kmax + 1e-9)
    pci, cci = slope(t_cal[m], V[m])
    ai, bi = pci
    TRi = (VR - bi) / ai
    J = np.array([-(VR - bi) / ai ** 2, -1 / ai])
    sTRi_cal = np.sqrt(J @ cci @ J)
    sTRi = np.sqrt(sTRi_cal ** 2 + (sVR / ai) ** 2)
    cin[lab] = (TRi, sTRi)
    say(f"  {lab} ({m.sum()} peaks): a' = {ai * 1e3:.3f} +/- {np.sqrt(cci[0, 0]) * 1e3:.3f} mV/ns, "
        f"b'' = {bi:.4f} +/- {np.sqrt(cci[1, 1]):.4f} V, r = {cci[0, 1] / np.sqrt(cci[0, 0] * cci[1, 1]):+.3f}")
    say(f"    Run 1 peak: T - D = {TRi:.2f} +/- {sTRi:.2f} ns  (calibration {sTRi_cal:.2f}, peak {sVR / ai:.2f})")
# nearest-peak: the Run 1 peak sits 0.02 V above the first 10 ns cable peak (kP = 10 ns)
i1 = np.flatnonzero(np.array([s == "cable_10ns" for s in src]) & (k_ == 1))[0]
near = 10 + (VR - V[i1]) / pg[0]
snear = np.sqrt(sV[i1] ** 2 + sVR ** 2) / pg[0]
say(f"  nearest cable peak (10 ns comb, k = 1, {V[i1]:.4f} V): T - D = 10 + (V_R - V_1)/a' = {near:.2f} +/- {snear:.2f} ns")
TD_vals = [cin[k][0] for k in cin] + [near]
TD_best, TD_stat = cin["first peaks only, kP <= 60 ns"]
TD_sys = (max(TD_vals) - min(TD_vals)) / 2
say(f"  recommended: T - D = {TD_best:.2f} +/- {TD_stat:.2f} (stat) +/- {TD_sys:.2f} (method) ns")
say(f"  compare: no-cable calibration + D from global fit gives {off:.2f} +/- {s_off:.2f} ns; "
    f"difference {off - TD_best:.2f} ns = the day-to-day gain/offset change")

# ---------------------------------------------------------------- calibration constants for the analysis scripts
m60 = (cab == 1) & (t_cal <= 60 + 1e-9)
p60, c60 = slope(t_cal[m60], V[m60])
consts = {
    "_note": "Written by calibration/200ns_delay_cable/calibrate_delay_cable.py. Read with calibration/tof_calibration.py.",
    "no_cable": {"_formula": "t_ns = (V - b) / a", "a_V_per_ns": a0, "b_V": b0,
                 "cov_ab": cov0.tolist(), "linear_max_ns": LIN_MAX},
    "cable_in": {"_formula": "t_minus_D_ns = (V - b) / a  (data taken with the delay cable)",
                 "a_V_per_ns": p60[0], "b_V": p60[1], "cov_ab": c60.tolist(),
                 "fit": "cable combs, kP <= 60 ns", "method_syst_ns": TD_sys},
    "delay_cable": {"D_ns": D, "stat_ns": sD, "syst_ns": D_tot_sys, "nominal_ns": 200.0},
    "bin_width_V": W,
}
with open(here.parent / "calibration_constants.json", "w") as fh:
    json.dump(consts, fh, indent=2)

with open(here / "delay_cable_results.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
with open(here / "delay_cable_peaks.csv", "w") as fh:
    fh.write("source,cable,period_ns,k,kP_ns,centroid_V,sigma_V,counts,used_in_fit,residual_ns\n")
    for i, r in enumerate(rows):
        fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]:.5f},{r[6]:.5f},{r[7]:.0f},{int(use[i])},{res_ns[i]:.3f}\n")

# ---------------------------------------------------------------- plots
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


C = {"no cable": "#52514e", "cable_10ns": "#2a78d6", "cable_20ns": "#2a9d5c", "cable_40ns": "#d6552a"}
fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
groups = [("no cable", cab == 0)] + [(nm, np.array([s == nm for s in src])) for nm, _, _ in cable_sets]
tt = t_cal + D * cab
for lab, m in groups:
    for sel, fill in ((m & use, C[lab]), (m & ~use, "none")):
        top.plot(tt[sel], V[sel], "o", ms=4, color=C[lab], mfc=fill,
                 label=(lab.replace("_", " ").replace("ns", " ns") if fill != "none" else None))
        bot.plot(tt[sel], res_ns[sel], "o", ms=4, color=C[lab], mfc=fill)
x = np.array([0, 470])
top.plot(x, a * x + b, color="#999994", lw=1)
top.set(ylabel="Peak centroid (V)",
        title=f"Global fit: V = a (kP + D·[cable]) + b,  D = {D:.2f} ± {sD:.2f} ns\n"
              f"filled: used (≤ {LIN_MAX:.0f} ns), open: not used")
top.legend(frameon=False, loc="upper left")
bot.axhline(0, color="#999994", lw=0.8)
bot.axvline(LIN_MAX, color="#999994", lw=0.8, ls=":")
bot.set(xlabel="True start-stop interval kP + D·[cable] (ns)", ylabel="Residual (ns)", ylim=(-6, 2))
style(top); style(bot)
fig.tight_layout()
fig.savefig(out / "delay_cable_global_fit.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.errorbar(tloc[lo], Dloc[lo], sloc[lo], fmt="o", ms=4, color="#2a78d6", label="≤ 360 ns")
ax.errorbar(tloc[~lo], Dloc[~lo], sloc[~lo], fmt="o", ms=4, mfc="none", color="#2a78d6", label="> 360 ns")
ax.axhspan(D - sD, D + sD, color="#d6552a", alpha=0.25, label=f"global fit {D:.2f} ± {sD:.2f} ns")
ax.axhline(200, color="#999994", ls="--", lw=1, label="nominal 200 ns")
ax.set(xlabel="Interval at TAC, interpolated on the no-cable 10 ns comb (ns)", ylabel="D for each cable peak (ns)",
       title="Delay from each cable peak (interpolation method; error bars: counting only)")
ax.legend(frameon=False, ncol=2, fontsize=8)
style(ax)
fig.tight_layout()
fig.savefig(out / "delay_cable_per_peak.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 4.5))
for (name, P, n), col in zip(cable_sets, ("#2a78d6", "#2a9d5c", "#d6552a")):
    ax.step(v, n, where="mid", color=col, lw=1.2, label=f"period {P} ns ({n.sum():.0f} counts)")
_, nref = np.loadtxt(nocab / "p001_r256_10s.csv", delimiter=",", unpack=True)
ax.step(v, -nref, where="mid", color="#52514e", lw=1.2, label="no cable, p001_r256 (drawn downward)")
ax.axhline(0, color="#999994", lw=0.6)
ax.set(xlim=(3.8, 10), ylim=(-12, 36), xlabel="MCA input voltage (V)", ylabel="Counts per 0.02 V bin",
       title="Cable tests (40 ns run with the 10 ns counts removed) against the no-cable 10 ns comb")
ax.legend(frameon=False, fontsize=8, ncol=2)
style(ax)
fig.tight_layout()
fig.savefig(out / "delay_cable_spectra.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- summary figures for the calibration report
# all no-cable calibrator spectra, one panel each
files = sorted(nocab.glob("p*_r*.csv"))
fig, axs = plt.subplots(len(files), 1, figsize=(10, 1.45 * len(files)), sharex=True)
for ax, f in zip(axs, files):
    P, Rg = (int(x) * 10 for x in re.match(r"p(\d+)_r(\d+)", f.stem).groups())
    vv, nn = np.loadtxt(f, delimiter=",", unpack=True)
    ax.bar(vv, nn, width=W, color="#52514e")
    ax.text(0.995, 0.85, f"{f.stem}: period {P} ns, range {Rg} ns", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    ax.set_ylim(0, nn.max() * 1.35)
    ax.set_yticks([])
    style(ax)
axs[-1].set(xlim=(0, 10), xlabel="MCA input voltage (V)")
fig.supylabel("Counts", fontsize=9)
fig.tight_layout()
fig.savefig(out / "calib_nocable_spectra.png", dpi=160)
plt.close(fig)

# cable-in calibration (first peaks, kP <= 60 ns) with the Run 1 peak marked
m = (cab == 1) & (t_cal <= 60 + 1e-9)
pci, _ = slope(t_cal[m], V[m])
fig, (top, bot) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
for nm, P, _ in cable_sets:
    s_ = m & np.array([s == nm for s in src])
    top.errorbar(t_cal[s_], V[s_], sV[s_], fmt="o", ms=5, color=C[nm], label=f"period {P} ns")
    bot.errorbar(t_cal[s_], (V[s_] - (pci[0] * t_cal[s_] + pci[1])) / pci[0], sV[s_] / pci[0],
                 fmt="o", ms=5, color=C[nm])
xx = np.array([0, 62])
top.plot(xx, pci[0] * xx + pci[1], color="#999994", lw=1, label="linear fit")
top.axhline(VR, color="#d6552a", ls="--", lw=1)
top.text(1, VR + 0.02, f"Run 1 peak {VR:.3f} V → {TD_best:.1f} ns", color="#d6552a", fontsize=8, va="bottom")
top.set(ylabel="Peak centroid (V)",
        title=f"Cable-in calibration: t − D = (V − {pci[1]:.4f} V) / ({pci[0] * 1e3:.3f} mV/ns)")
top.legend(frameon=False, loc="lower right")
bot.axhline(0, color="#999994", lw=0.8)
bot.set(xlabel="k × period = interval minus cable delay (ns)", ylabel="Residual (ns)")
style(top); style(bot)
fig.tight_layout()
fig.savefig(out / "calib_cable_in_fit.png", dpi=160)
plt.close(fig)
