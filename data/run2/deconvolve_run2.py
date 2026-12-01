"""Deconvolution of the Run 2 (1.36 m) timing peak.

Model: measured = (resolution) * (one-sided exponential starting at t0) + flat background,
resolution = two Gaussians with a common centre.
1. Forward fit of that convolution, Poisson likelihood. Gives the kernel, t0 and tau (profile error).
2. Direct deconvolution: Richardson-Lucy with the kernel from step 1, applied to the
   background-subtracted spectrum. The result should be a step at t0 followed by exp(-(t - t0)/tau).
   An exponential fit to the deconvolved spectrum is compared with the EMG tau.
The electronics alone (ORTEC 462 calibrator peaks) are one bin wide, so the kernel width is the
detector/discriminator timing spread, not the TAC. Same time axis as plot_run2_time.py."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, curve_fit
from scipy.special import erfc, erfcx

here = Path(__file__).parent
A_, B_ = 0.02278, -0.51  # V/ns, V
to_ns = lambda volts: (volts - B_) / A_
cv, cn = np.loadtxt(here.parents[1] / "calibration" / "cabletest_220ns.csv", delimiter=",", unpack=True)
i = np.flatnonzero(cn)
g = np.split(i, np.flatnonzero(np.diff(i) > 2) + 1)[0]
T0 = to_ns(np.average(cv[g], weights=cn[g]))
v, n = np.loadtxt(here / "run2_1-36m_dec1.csv", delimiter=",", unpack=True)
t = to_ns(v) - T0 + 20
dt = t[1] - t[0]


def emg(x, N, t0, s, tau):
    """Counts per bin of N events with time t0 + Exp(tau) + Gauss(0, s)."""
    u = x - t0
    z = (s / tau - u / s) / np.sqrt(2)
    with np.errstate(over="ignore"):  # erfcx form is stable for z > 0 (small tau)
        val = np.where(z > 0, np.exp(-u**2 / (2 * s**2)) * erfcx(np.maximum(z, 0)),
                       np.exp(s**2 / (2 * tau**2) - u / tau) * erfc(np.minimum(z, 0)))
    return N * dt / (2 * tau) * val


# ---- 1. forward fit ----
# Resolution = two Gaussians with a common centre (narrow core + wide wings); one Gaussian
# gives deviance/ndf = 45 because the peak has both a sharp core and broad wings.
LO, HI = -20, 40
k = (t > LO) & (t < HI)
x, y = t[k], n[k]


def unpack(q):
    return np.exp(q[0]), q[1], np.exp(q[2]), np.exp(q[3]), 1 / (1 + np.exp(-q[4])), np.exp(q[5]), np.exp(q[6])


def model(q, x=x):
    N, t0, s1, s2, f, tau, b = unpack(q)
    return f * emg(x, N, t0, s1, tau) + (1 - f) * emg(x, N, t0, s2, tau) + b


nll = lambda q: np.sum(model(q) - y * np.log(model(q)))
q = [np.log(y.sum()), 5, np.log(1.5), np.log(5), 0, np.log(1.5), np.log(2)]
for _ in range(6):
    q = minimize(nll, q, method="Nelder-Mead", options={"maxiter": 80000, "xatol": 1e-10, "fatol": 1e-10}).x
N, t0, s1, s2, f, tau, bkg = unpack(q)
m = model(q)
dev = 2 * np.sum(m - y + y * np.log(np.maximum(y, 1e-12) / m)) / (len(x) - 7)


def profile(tau_fixed):  # minimum NLL with tau held fixed
    qq = np.delete(q, 5)
    full = lambda r: np.insert(r, 5, np.log(tau_fixed))
    for _ in range(3):
        qq = minimize(lambda r: nll(full(r)), qq, method="Nelder-Mead",
                      options={"maxiter": 40000, "xatol": 1e-9, "fatol": 1e-9}).x
    return nll(full(qq))


# 1-sigma interval: delta NLL = 0.5 x deviance/ndf (scaled for the extra scatter)
scan = np.linspace(0.3 * tau, 2.0 * tau, 35)
prof = np.array([profile(s) for s in scan]) - nll(q)
inside = scan[prof < 0.5 * dev]
tau_lo, tau_hi = inside.min(), inside.max()
no_exp = profile(1e-3) - nll(q)
print(f"Fit {LO}..{HI} ns: N={N:.0f}, t0={t0:.2f} ns, sigma1={s1:.2f} ns, sigma2={s2:.2f} ns, f(core)={f:.2f}, "
      f"tau={tau:.2f} (+{tau_hi - tau:.2f} -{tau - tau_lo:.2f}) ns, B={bkg:.2f}/bin, deviance/ndf={dev:.2f}")
print(f"  NLL increase with no exponential (tau -> 0): {no_exp:.1f}  (2*dNLL/(dev/ndf) = {2 * no_exp / dev:.1f})")
# ---- 2. Richardson-Lucy deconvolution ----
j = np.arange(-int(5 * s2 / dt) - 1, int(5 * s2 / dt) + 2)
psf = f / s1 * np.exp(-0.5 * (j * dt / s1) ** 2) + (1 - f) / s2 * np.exp(-0.5 * (j * dt / s2) ** 2)
psf /= psf.sum()
w = (t > -60) & (t < 80)
tw = t[w]
d = np.clip(n[w] - bkg, 0, None)


def richardson_lucy(d, psf, iters):
    u = np.full_like(d, d.mean())
    for _ in range(iters):
        c = np.convolve(u, psf, mode="same")
        u *= np.convolve(d / np.maximum(c, 1e-12), psf[::-1], mode="same")
    return u


ITERS = (20, 100, 500)
dec = {it: richardson_lucy(d, psf, it) for it in ITERS}
it_best = 100
u = dec[it_best]

# exponential fit to the deconvolved spectrum, from the peak to where it falls to ~1 count
pk = tw[u.argmax()]
e = (tw >= pk + dt) & (tw <= pk + 20)
expo = lambda x, a, l: a * np.exp(-(x - pk) / l)
pe, ce = curve_fit(expo, tw[e], u[e], p0=[u.max(), tau], sigma=np.sqrt(np.maximum(u[e], 1)))
print(f"RL ({it_best} it.): onset at {pk:.2f} ns, exponential fit tau = {pe[1]:.2f} ± {np.sqrt(ce[1, 1]):.2f} ns")
for it in ITERS:
    pi, _ = curve_fit(expo, tw[e], dec[it][e], p0=[u.max(), tau], sigma=np.sqrt(np.maximum(dec[it][e], 1)))
    print(f"   {it:4d} iterations: tau = {pi[1]:.2f} ns, peak bin = {dec[it].max():.0f}")
recon = np.convolve(u, psf, mode="same") + bkg

# ---- plots ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
a1.errorbar(t, n, np.sqrt(n), fmt="o", ms=3, color="#52514e", label="data", zorder=1)
xx = np.linspace(LO, HI, 800)
a1.plot(xx, model(q, xx), color="#2a78d6", lw=2, label="(2 Gaussians) ⊗ exponential + B")
a1.plot(tw, recon, color="#e07b39", lw=1.2, ls="--", label=f"RL result re-convolved ({it_best} it.)")
a1.text(0.97, 0.66, f"t0 = {t0:.2f} ns\nsigma = {s1:.2f}, {s2:.2f} ns (core {f:.0%})\ntau = {tau:.2f} +{tau_hi - tau:.2f} -{tau - tau_lo:.2f} ns\nB = {bkg:.1f} / bin\n"
        f"deviance/ndf = {dev:.1f}", transform=a1.transAxes, ha="right", va="top")
a1.set(xlim=(-15, 40), xlabel="Time minus first cable-test peak + 20 ns (ns)",
       ylabel=f"Counts per {dt:.3f} ns bin", title="Run 2: measured peak and forward fit")
a1.legend(frameon=False, loc="upper right")

for it, col in zip(ITERS, ("#c9c8c3", "#2a78d6", "#8fb9e8")):
    a2.step(tw, dec[it], where="mid", color=col, lw=2 if it == it_best else 1, label=f"Richardson-Lucy, {it} it.")
xe = np.linspace(pk, pk + 30, 200)
a2.plot(xe, expo(xe, *pe), color="#e07b39", lw=2, label=f"exp fit: tau = {pe[1]:.2f} ns")
a2.plot(xe, N * dt / tau * np.exp(-(xe - t0) / tau), color="#52514e", lw=1, ls=":",
        label=f"forward-fit exponential, tau = {tau:.2f} ns")
a2.set(xlim=(-15, 40), yscale="log", ylim=(0.5, 3e4), xlabel="Time minus first cable-test peak + 20 ns (ns)",
       ylabel=f"Deconvolved counts per {dt:.3f} ns bin", title=f"Deconvolved (kernel: sigma {s1:.2f} & {s2:.2f} ns)")
a2.legend(frameon=False, loc="upper right")
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(here / "run2_deconvolution.png", dpi=180)
