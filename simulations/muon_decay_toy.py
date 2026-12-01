"""
muon_decay_toy.py  -  how long to see decay in flight, and simulated data to practise on

Uses the model in muon_tof_sim.py (same paddles, source and transport). Three parts:

  1. Separation scan, 5 to 350 cm: rate, decay loss, and the live time needed to see the decay at
     3 sigma from the count ratio of two positions (time split optimally between them).
     Answers: does moving the paddles closer help?
  2. Toy experiments: Poisson counts at the 7 standard positions for a chosen live time, fit of the
     decay amplitude s (s = 1 is the true lifetime, tau_fit = tau0 / s), repeated many times.
     Run once with perfect geometry and once with every separation 1 mm larger than believed.
  3. Simulated data files (sim_data/):
       counts_<label>.csv     counts per position for several live times, with the expected values
       events_30min.csv       one 30-minute run per position: separation and measured stop-start time

Run:  python3 muon_decay_toy.py     (about 30 s)   ->  figures/v2/fig5_decay_time.png, sim_data/*.csv
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import muon_tof_sim as sim

YEAR = 3.156e7
rng = np.random.default_rng(20261113)
os.makedirs("sim_data", exist_ok=True)
os.makedirs(sim.OUT_DIR, exist_ok=True)

# ------------------------------------------------------------------------------------------------
# 1. Separation scan
# ------------------------------------------------------------------------------------------------
SCAN = np.array([5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300, 350.0])
scan = sim.simulate(n=500_000, heights=SCAN, seed=11)
R = sim.col(scan, "rate")                 # coincidence rate, 1/s
d_dec = sim.col(scan, "loss_decay")       # fraction lost to decay in flight
d_rng = sim.col(scan, "loss_range")       # fraction stopped between the paddles

def t_3sigma(i, j):
    """Total live time (s) to see the decay difference between positions i and j at 3 sigma.
    ln(N_j/N_i) has variance 1/(R_i t_i) + 1/(R_j t_j); the best split is t ~ 1/sqrt(R), giving
    variance (1/sqrt(R_i) + 1/sqrt(R_j))^2 / T."""
    return 9 * (R[i]**-0.5 + R[j]**-0.5)**2 / (d_dec[j] - d_dec[i])**2

print("1. Separation scan")
print(f"{'h (cm)':>7} {'rate (/s)':>10} {'decay loss (ppm)':>17} {'stopped (ppm)':>14} "
      f"{'years for 3 sigma, paired with 5 cm':>36} {'paired with 50 cm':>18}")
for k, h in enumerate(SCAN):
    a = t_3sigma(0, k) / YEAR if k > 0 else float("nan")
    b = t_3sigma(4, k) / YEAR if k > 4 else float("nan")
    print(f"{h:7.0f} {R[k]:10.3f} {d_dec[k]*1e6:17.1f} {d_rng[k]*1e6:14.1f} {a:36.1f} {b:18.1f}")
best = min(((t_3sigma(i, j), i, j) for i in range(len(SCAN)) for j in range(i + 1, len(SCAN))))
print(f"   best pair: {SCAN[best[1]]:.0f} and {SCAN[best[2]]:.0f} cm, {best[0]/YEAR:.1f} years in total "
      f"(share of time at the far position: {R[best[1]]**0.5/(R[best[1]]**0.5+R[best[2]]**0.5):.0%})")

# ------------------------------------------------------------------------------------------------
# 2. Toy experiments at the 7 standard positions
# ------------------------------------------------------------------------------------------------
std = sim.simulate(n=1_000_000, seed=sim.SEED, keep_events=True)
H = sim.col(std, "h")
R7, dec7, rng7 = sim.col(std, "rate"), sim.col(std, "loss_decay"), sim.col(std, "loss_range")
R_nodecay = sim.col(std, "rate_reach") * sim.EFF_PADDLE**2       # what the analyst divides by
# acceptance error: every true separation is 1 mm larger than the analyst believes
G0 = np.array([sim.acceptance_cosn(h, 2.0)[0] for h in H])
eps_1mm = np.log(np.array([sim.acceptance_cosn(h + 0.1, 2.0)[0] for h in H]) / G0)

def fit_amplitude(N, t_live, eps=0.0):
    """Fit ln(N_i / M_i) = a - s * delta_i by weighted least squares (weights N_i), where
    M_i = R_nodecay_i * t_live is the expected count with no decay. Returns s (array over toys)."""
    y = np.log(N / (R_nodecay * t_live))
    w = N
    x = dec7
    Sw, Sx, Sy = w.sum(-1), (w * x).sum(-1), (w * y).sum(-1)
    Sxx, Sxy = (w * x * x).sum(-1), (w * x * y).sum(-1)
    return -(Sw * Sxy - Sx * Sy) / (Sw * Sxx - Sx**2)

def toys(t_live, n_toys=4000, eps=0.0):
    """Generate n_toys experiments with t_live seconds per position. eps shifts the true log-rate."""
    mu = R7 * np.exp(eps) * t_live
    N = rng.poisson(mu, size=(n_toys, len(H))).astype(float)
    return fit_amplitude(N, t_live), N

PLANS = [("30 min", 1800.0), ("1 day", 86400.0), ("1 month", YEAR / 12), ("1 year", YEAR), ("5 years", 5 * YEAR)]
print("\n2. Toy experiments, 7 positions (50 to 350 cm), time is PER POSITION")
print(f"{'live time':>10} {'counts at 350 cm':>17} {'fitted s: mean':>15} {'spread':>9} {'significance':>13} "
      f"{'with 1 mm error: mean':>22}")
sig_time, sig_spread, keep = [], [], {}
for label, t in PLANS:
    s0, N0 = toys(t)
    s1, _ = toys(t, eps=eps_1mm)
    sig_time.append(t * len(H) / YEAR); sig_spread.append(s0.std())
    keep[label] = (s0, s1)
    print(f"{label:>10} {R7[-1]*t:17.3e} {s0.mean():15.2f} {s0.std():9.2f} {1/s0.std():13.2f} {s1.mean():22.2f}")
    # one data set per plan, written out
    with open(os.path.join("sim_data", f"counts_{label.replace(' ', '_')}.csv"), "w") as f:
        f.write("h_cm,live_time_s,counts,expected_no_decay,expected_with_decay,decay_loss_ppm,stopped_ppm\n")
        for i in range(len(H)):
            f.write(f"{H[i]:.0f},{t:.0f},{N0[0, i]:.0f},{R_nodecay[i]*t:.2f},{R7[i]*t:.2f},"
                    f"{dec7[i]*1e6:.2f},{rng7[i]*1e6:.2f}\n")
print("   s = 1 is the true lifetime; tau_fit = 2.197 us / s. Significance = 1 / spread.")

# event-level data for one 30-minute run per position
n_ev = 0
with open(os.path.join("sim_data", "events_30min.csv"), "w") as f:
    f.write("h_cm,t_stop_minus_start_ns\n")
    for r in std:
        ev = r["events"]
        k = rng.poisson(r["rate"] * 1800.0)
        idx = rng.choice(len(ev["w"]), size=k, p=ev["w"] / ev["w"].sum())
        n_ev += k
        for t in ev["t_meas"][idx]:
            f.write(f"{r['h']:.0f},{t:.3f}\n")
print(f"\n3. Wrote sim_data/counts_*.csv and sim_data/events_30min.csv ({n_ev:,} events)")

# ------------------------------------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------------------------------------
sim.style()
S, INK2 = sim.SERIES, sim.INK2
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4))
for i0, colr in ((0, S[0]), (2, S[1]), (4, S[2])):
    js = np.arange(i0 + 1, len(SCAN))
    a1.plot(SCAN[js], [t_3sigma(i0, j) / YEAR for j in js], "o-", ms=5, lw=1.6, color=colr,
            label=f"near position at {SCAN[i0]:.0f} cm")
a1.set(yscale="log", xlabel="far position h (cm)", ylabel="total live time for 3σ (years)",
       title="Closer paddles need more time, not less", xlim=(0, 365))
a1.legend(fontsize=8.5, loc="upper right")

tt = np.geomspace(1e-4, 100, 50)
a2.plot(sig_time, 1 / np.array(sig_spread), "o", ms=7, color=S[0], mec=sim.SURF, mew=1, label="toy experiments")
ref = 1 / (sig_spread[-1] * np.sqrt(sig_time[-1]))
a2.plot(tt, ref * np.sqrt(tt), color=INK2, lw=1.1, ls="--", label=r"$\propto\sqrt{\mathrm{time}}$")
a2.axhline(3, color=INK2, lw=0.8, ls=":")
a2.text(1.2e-4, 3.3, "3σ", fontsize=9, color=INK2)
a2.set(xscale="log", yscale="log", xlabel="total live time, 7 positions (years)",
       ylabel="significance of the decay signal (σ)", title="Significance grows as √time")
a2.legend(fontsize=8.5, loc="upper left")

s0, s1 = keep["5 years"]
bins = np.linspace(-5, 3, 81)
a3.hist(s0, bins, histtype="stepfilled", color=S[0], alpha=0.3)
a3.hist(s0, bins, histtype="step", color=S[0], lw=1.6, label="geometry known exactly")
a3.hist(s1, bins, histtype="step", color=S[1], lw=1.6, label="separations off by 1 mm")
a3.axvline(1, color=INK2, lw=0.9, ls="--")
a3.text(1.05, a3.get_ylim()[1] * 0.96, "true\nlifetime", fontsize=8.5, color=INK2, va="top")
a3.axvline(0, color=INK2, lw=0.9, ls=":")
a3.text(-0.05, a3.get_ylim()[1] * 0.96, "no\ndecay", fontsize=8.5, color=INK2, va="top", ha="right")
a3.set(xlabel="fitted decay amplitude s  (τ fitted = τ₀ / s)", ylabel="toy experiments per bin",
       title="4000 simulated 35-year runs (5 years per position)")
a3.legend(fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(sim.OUT_DIR, "fig5_decay_time.png"))
print(f"figure: {sim.OUT_DIR}/fig5_decay_time.png")
