"""Monte Carlo data for a muon TOF / lifetime apparatus, 10 paddle separations.
Reuses the physics of ../muon_tof_sim.py (source spectrum, geometry, energy loss, decay in flight) by import.
Run:  python3 mc_lifetime/simulate.py     (writes mc_lifetime/data/*.csv)
All assumptions are listed in the CONFIG block below and in data/README.md."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import muon_tof_sim as sim                       # importing runs nothing (main is guarded)

# ------------------------------------------------------------------ CONFIG
HEIGHTS = [50, 75, 100, 125, 150, 200, 250, 300, 350, 400]    # cm
T_LIVE = 84606.5                    # s, live time per separation (= real Run 1)
SEED = 20261201
N_MUONS = 2_000_000                 # importance-sampled muons per height (passing-through sample)
N_LOW = 3_000_000                   # low-momentum muons for the stopping rates
W, L, T = sim.W_PAD, sim.L_PAD, sim.T_PAD
TAU0 = sim.TAU0                     # 2196.98 ns (mu+ free decay, PDG)
TAU_MINUS = 2026.3                  # ns, mu- in carbon (Suzuki et al. 1987; also MC_NOTES.md)
R_PLUS_MINUS = 1.25                 # mu+/mu- ratio of stopped muons (CAPRICE94 ~1.24; MC_NOTES.md)
P_PLUS = R_PLUS_MINUS / (1 + R_PLUS_MINUS)
SINGLES = 42.0                      # s^-1 per paddle (SIM_NOTES.md section 1)
# TAC / MCA (Run 1)
CABLE, OFFSET = 200.0, 15.0         # ns delay cable, fixed electronics offset
NBIN, BW, T0 = 500, 0.877, 22.51    # MCA bins, ns/bin, first-bin low edge
SIGMA_1M = 3.5                      # ns, total timing sigma at h = 100 cm (measured)
# decay-mode histogram
D_BW, D_MAX, D_MIN = 20.0, 20000.0, 100.0   # ns
EFF_E_A = 0.95                      # electron (from muon stopped in A) detection in B once geometry is hit
E_THR, DEDX = 1.0, 2.0              # MeV threshold, MeV/cm minimum-ionising in plastic (electron in B)
P_LOW_MAX = 0.30                    # GeV/c, stopping muons all lie below this

def tac_edges(): return T0 + BW * np.arange(NBIN + 1)
def decay_edges(): return np.arange(0.0, D_MAX + D_BW, D_BW)

def mixed_decay_times(rng, n):
    """Decay times (ns) and mask of those that produce an electron. mu+: exp(-t/tau0).
    mu-: exp(-t/tau-), electron only with probability tau-/tau0 (rest are captured)."""
    plus = rng.random(n) < P_PLUS
    t = np.where(plus, rng.exponential(TAU0, n), rng.exponential(TAU_MINUS, n))
    has_e = plus | (rng.random(n) < TAU_MINUS / TAU0)
    return t, has_e

# ------------------------------------------------------------------ stopping rates (low momentum)
def stopping_samples(rng, h):
    """Weighted low-p muons. Returns rate (s^-1) and arrays (weight, depth) for muons that
    (a) stop in A,  (b) pass A and stop in B.  depth = vertical depth below the paddle's top face, cm."""
    f = sim.SOURCE_MODELS[sim.SOURCE_MODEL][0]
    n = N_LOW
    p = sim.P_LO + (P_LOW_MAX - sim.P_LO) * rng.random(n)
    g = 1.0 / (P_LOW_MAX - sim.P_LO)
    Ts = np.sqrt((p * 1e3) ** 2 + sim.M_MU ** 2) - sim.M_MU
    area = W * L
    # (a) stop in A: direction uniform in cos(theta), flux through A = I cos(theta) dOmega
    c = np.clip(rng.random(n), 1e-3, 1.0)
    wA = np.maximum(f(p, c), 0) * c * 2 * np.pi * area / (n * g)
    _, _, _, sA = sim.TR["pvt"].cross(Ts, T / c)
    depthA = np.interp(Ts, sim.T_GRID, sim.TR["pvt"].R) / sim.TR["pvt"].rho * c
    mA = sA
    # (b) pass A, stop in B: same geometry/weight as simulate()
    xA, yA = (rng.random(n) - .5) * W, (rng.random(n) - .5) * L
    xB, yB = (rng.random(n) - .5) * W, (rng.random(n) - .5) * L
    r = np.sqrt(h ** 2 + (xB - xA) ** 2 + (yB - yA) ** 2); cb = h / r
    wB = np.maximum(f(p, cb), 0) * cb ** 2 / r ** 2 * area ** 2 / (n * g)
    T1, _, _, s1 = sim.TR["pvt"].cross(Ts, T / cb)
    T2, _, tp2, s2 = sim.TR["air"].cross(T1, (h - T) / cb)
    T3, _, tp3, s3 = sim.TR["pvt"].cross(T2, T / cb)
    mB = ~s1 & ~s2 & s3
    wB = wB * mB * np.exp(-tp2 / TAU0)
    depthB = np.interp(T2, sim.T_GRID, sim.TR["pvt"].R) / sim.TR["pvt"].rho * cb
    return dict(rateA=wA[mA].sum(), rateB=wB.sum(), essB=wB.sum() ** 2 / max((wB ** 2).sum(), 1e-30),
                essA=wA[mA].sum() ** 2 / max((wA[mA] ** 2).sum(), 1e-30),
                wA=wA[mA], dA=depthA[mA], wB=wB[mB], dB=depthB[mB])

def pick(rng, w, d, n):
    i = rng.choice(len(w), n, p=w / w.sum())
    return np.clip(d[i], 0.0, T)

# ------------------------------------------------------------------ one separation
def run_height(h, res, rng):
    out = {"h": h}
    # --- (1) through-going coincidences (true TOF peak)
    ev = res["events"]; w = ev["w"]
    out["rate_coinc"] = res["rate"]
    n_c = rng.poisson(w.sum() * T_LIVE)
    idx = rng.choice(len(w), n_c, p=w / w.sum())
    t_true = ev["tof"][idx]
    t_meas = ev["t_meas"][idx] + rng.normal(0, SIG_EXTRA, n_c)   # + light transit, + base jitter, + extra jitter
    t_tac = CABLE + OFFSET + t_meas
    out["n_coinc"] = n_c
    out["mean_true_tof"] = float(t_true.mean())
    out["tof_sigma_meas"] = float(t_meas.std())
    # --- stopping muons
    st = stopping_samples(rng, h)
    out["rate_stopA"], out["rate_stopB"] = st["rateA"], st["rateB"]
    out["ess_low"] = min(st["essA"], st["essB"])
    # (2) stopped in A, electron hits B  -> delayed TAC stop
    nA = rng.poisson(st["rateA"] * T_LIVE)
    dA = pick(rng, st["wA"], st["dA"], nA)
    td, he = mixed_decay_times(rng, nA)
    z0 = 0.5 - dA
    ct = rng.random(nA)                       # cos(theta_e) of a downward electron; upward half is lost
    down = rng.random(nA) < 0.5
    ph = rng.random(nA) * 2 * np.pi
    dz = z0 + h
    tan = np.sqrt(1 - ct ** 2) / ct
    x = (rng.random(nA) - .5) * W + dz * tan * np.cos(ph)
    y = (rng.random(nA) - .5) * L + dz * tan * np.sin(ph)
    hit = down & he & (np.abs(x) < W / 2) & (np.abs(y) < L / 2) & (rng.random(nA) < EFF_E_A)
    t_dec = (CABLE + OFFSET + td + dz / ct / sim.C + rng.normal(0, SIGMA_1M, nA))[hit]
    out["n_stopA"] = nA; out["n_stopA_trig"] = int(hit.sum())
    # (3) accidentals A start, B stop (uniform in the TAC window)
    win = NBIN * BW
    n_acc = rng.poisson(SINGLES * SINGLES * win * 1e-9 * T_LIVE)
    t_acc = T0 + win * rng.random(n_acc)
    allt = np.concatenate([t_tac, t_dec, t_acc])
    cnt_all, _ = np.histogram(allt, tac_edges())
    cnt_c, _ = np.histogram(t_tac, tac_edges()); cnt_d, _ = np.histogram(t_dec, tac_edges())
    out["tof_coinc_in"], out["tof_decayA_in"] = int(cnt_c.sum()), int(cnt_d.sum())
    out["tof_acc_in"] = n_acc; out["tof_total"] = int(cnt_all.sum())
    tof_hist = cnt_all
    # --- decay (lifetime) mode
    nB = rng.poisson(st["rateB"] * T_LIVE)
    dB = pick(rng, st["wB"], st["dB"], nB)
    td, he = mixed_decay_times(rng, nB)
    ct = rng.random(nB); dn = rng.random(nB) < 0.5               # |cos|, down/up
    path = np.where(dn, (T - dB) / ct, dB / ct)
    det = he & (DEDX * path > E_THR)
    inwin = (td >= D_MIN) & (td < D_MAX)
    sel = det & inwin
    n_start = n_c + nB                                          # prompt A.B coincidences that start the TDC
    n_acc2 = rng.poisson(n_start * SINGLES * (D_MAX - D_MIN) * 1e-9)
    t_acc2 = D_MIN + (D_MAX - D_MIN) * rng.random(n_acc2)
    dec_hist, _ = np.histogram(np.concatenate([td[sel], t_acc2]), decay_edges())
    out.update(n_stopB=nB, n_stopB_rec=int(sel.sum()), dec_acc=n_acc2, dec_total=int(dec_hist.sum()),
               effB=float(det[he].mean()) if he.any() else np.nan, n_start=n_start)
    return out, tof_hist, dec_hist

def write_hist(path, edges, cnt):
    with open(path, "w") as f:
        f.write("bin_low_ns,bin_high_ns,counts\n")
        for lo, hi, c in zip(edges[:-1], edges[1:], cnt):
            f.write(f"{lo:.3f},{hi:.3f},{int(c)}\n")

def main():
    global SIG_EXTRA
    t0 = time.time()
    data = os.path.join(HERE, "data"); os.makedirs(data, exist_ok=True)
    res = sim.simulate(n=N_MUONS, heights=np.array(HEIGHTS, float), keep_events=True, seed=SEED)
    r100 = res[HEIGHTS.index(100)]
    SIG_EXTRA = float(np.sqrt(SIGMA_1M ** 2 - r100["tmeas_sd"] ** 2))
    print(f"extra Gaussian jitter {SIG_EXTRA:.3f} ns (sim light-transit+jitter sigma at 1 m = {r100['tmeas_sd']:.3f} ns)")
    rows = []
    for r in res:
        h = int(r["h"])
        rng = np.random.default_rng([SEED, h])
        o, tof, dec = run_height(h, r, rng)
        o["ess_main"] = r["ess"]
        write_hist(os.path.join(data, f"tof_h{h}.csv"), tac_edges(), tof)
        write_hist(os.path.join(data, f"decay_h{h}.csv"), decay_edges(), dec)
        rows.append(o)
        pk = tac_edges()[:-1][np.argmax(tof)] + BW / 2
        print(f"h={h:3d} coinc={o['n_coinc']:8d} rate={o['rate_coinc']:.3f}/s stopA={o['n_stopA']:5d} (trig B {o['n_stopA_trig']:4d}) "
              f"stopB={o['n_stopB']:4d} (rec {o['n_stopB_rec']:4d}) accTOF={o['tof_acc_in']} accDec={o['dec_acc']} "
              f"tofsum={o['tof_total']} decsum={o['dec_total']} peak={pk:.1f} sigma={o['tof_sigma_meas']:.2f} ess={o['ess_main']:.0f}/{o['ess_low']:.0f}")
    cols = [("h_cm", "h"), ("coincidence_counts", "n_coinc"), ("coincidence_rate_per_s", "rate_coinc"),
            ("stopped_in_A_muons", "n_stopA"), ("stopped_in_A_decays_recorded_tof", "tof_decayA_in"),
            ("stopped_in_B_muons", "n_stopB"), ("stopped_in_B_decays_recorded_decay", "n_stopB_rec"),
            ("accidentals_tof_hist", "tof_acc_in"), ("accidentals_decay_hist", "dec_acc"),
            ("tof_hist_total", "tof_total"), ("decay_hist_total", "dec_total"),
            ("decay_mode_starts", "n_start"), ("mean_true_tof_ns", "mean_true_tof"),
            ("tof_sigma_measured_ns", "tof_sigma_meas"), ("B_electron_efficiency", "effB")]
    with open(os.path.join(data, "summary.csv"), "w") as f:
        f.write(",".join(c for c, _ in cols) + ",tau0_ns,tau_minus_ns,mu_plus_over_minus,singles_per_s\n")
        for o in rows:
            f.write(",".join(f"{o[k]:.6g}" if isinstance(o[k], float) else str(o[k]) for _, k in cols)
                    + f",{TAU0:.4f},{TAU_MINUS},{R_PLUS_MINUS},{SINGLES}\n")
    print(f"done in {time.time()-t0:.0f} s")

if __name__ == "__main__":
    main()
