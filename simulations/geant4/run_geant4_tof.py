"""
Geant4 time-of-flight study built on muon_tof_sim.py.

  1. muons (momentum, angle, charge, weight) are sampled with the SAME source model and geometry as
     muon_tof_sim.simulate(),
  2. Geant4 (paddle_tof.cc) transports them through paddle A, the air and paddle B,
  3. this script plots the time spent inside a paddle and the A -> B time of flight.

Run from anywhere:  python3 geant4/run_geant4_tof.py [muons_per_height]
Outputs are written to geant4/output/.
"""
import os
import shlex
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import muon_tof_sim as sim          # noqa: E402  (source model, geometry, constants, plot style)
import matplotlib.pyplot as plt     # noqa: E402

OUT = os.path.join(HERE, "output")
EXE = os.path.join(OUT, "paddle_tof")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
SHOW_H = [50, 200, 350]             # separations drawn in the figure


def build():
    flags = lambda opt: shlex.split(subprocess.check_output(["geant4-config", opt], text=True))
    prefix = flags("--prefix")[0]
    cmd = (["clang++", os.path.join(HERE, "paddle_tof.cc"), "-o", EXE]
           + [f for f in flags("--cflags") if not f.startswith(("-W", "-fdebug"))]
           + flags("--libs") + [f"-Wl,-rpath,{prefix}/lib"])
    subprocess.run(cmd, check=True)


def write_primaries(h, path, rng):
    """Same sampling as sim.simulate(): momentum from the vertical spectrum, one point on each paddle."""
    f = sim.SOURCE_MODELS[sim.SOURCE_MODEL][0]
    cdf = sim._cumtrapz(f(sim.P_GRID, 1.0), sim.P_GRID)
    p = np.interp(rng.random(N) * cdf[-1], cdf, sim.P_GRID)                  # GeV/c
    g_p = f(p, 1.0) / cdf[-1]
    xA, yA = (rng.random(N) - 0.5) * sim.W_PAD, (rng.random(N) - 0.5) * sim.L_PAD
    xB, yB = (rng.random(N) - 0.5) * sim.W_PAD, (rng.random(N) - 0.5) * sim.L_PAD
    d = np.stack([xB - xA, yB - yA, np.full(N, -h)], axis=1)
    r = np.linalg.norm(d, axis=1)
    u = d / r[:, None]
    cos_t = h / r
    w = f(p, cos_t) * cos_t**2 / r**2 * (sim.W_PAD * sim.L_PAD)**2 / (N * g_p)  # rate contribution, 1/s
    # start 1 mm above the top face of A, on the straight line through the two sampled mid-plane points
    back = (sim.T_PAD / 2 + 0.1) / cos_t
    start = np.stack([xA, yA, np.full(N, h / 2)], axis=1) - back[:, None] * u
    T = np.sqrt((p * 1e3)**2 + sim.M_MU**2) - sim.M_MU                        # MeV
    fp = sim.frac_plus_caprice(p * cos_t)
    q = np.where(rng.random(N) < fp, 1, -1)
    np.savetxt(path, np.column_stack([q, T, start, u, w]),
               fmt=["%d", "%.6g", "%.7f", "%.7f", "%.7f", "%.9f", "%.9f", "%.9f", "%.8g"])


def main():
    if not sim.SOURCE_MODEL.startswith("caprice") or sim.OVERBURDEN:
        sys.exit("this script assumes the CAPRICE source model and OVERBURDEN = 0")
    os.makedirs(OUT, exist_ok=True)
    print("compiling Geant4 application ...", flush=True)
    build()

    rng = np.random.default_rng(sim.SEED)
    data = {}
    for h in sim.HEIGHTS.astype(int):
        prim, hits = os.path.join(OUT, f"primaries_{h}.txt"), os.path.join(OUT, f"hits_{h}.csv")
        write_primaries(float(h), prim, rng)
        with open(os.path.join(OUT, f"geant4_{h}.log"), "w") as log:
            subprocess.run([EXE, str(h), str(sim.W_PAD), str(sim.L_PAD), str(sim.T_PAD), prim, hits,
                            str(sim.SEED + h)], check=True, stdout=log, stderr=subprocess.STDOUT)
        data[h] = np.genfromtxt(hits, delimiter=",", names=True)
        os.remove(prim)
        print(f"h = {h} cm done", flush=True)

    py = {int(r["h"]): r for r in sim.simulate(n=300_000)}      # your Python MC, as a cross-check

    summary = [f"{N:,} muons per height; weighted by the coincidence rate of each muon",
               f"{'h':>4} {'coinc frac':>10} | in paddle A (ps): {'median':>7} {'5%':>6} {'95%':>6} {'99%':>6} |"
               f" A->B (ns): {'mean':>7} {'sd':>6} {'python mean':>11}"]
    res = {}
    for h, d in data.items():
        inA = d["tinA"] >= 0
        both = inA & (d["tinB"] >= 0)                                      # geometric A.B coincidence
        w = d["weight"][both]
        dtA = (d["toutA"] - d["tinA"])[both] * 1e3                         # ps
        tof = (0.5 * (d["tinB"] + d["toutB"]) - 0.5 * (d["tinA"] + d["toutA"]))[both]   # mid to mid, ns
        res[h] = dict(w=w, dtA=dtA, tof=tof)
        q = sim.wquantile(dtA, w, [0.5, 0.05, 0.95, 0.99])
        summary.append(f"{h:4d} {w.sum() / d['weight'][inA].sum() if inA.any() else 0:10.4f} |"
                       f"                   {q[0]:7.2f} {q[1]:6.2f} {q[2]:6.2f} {q[3]:6.2f} |"
                       f"            {sim.wmean(tof, w):7.4f} {sim.wstd(tof, w):6.3f} {py[h]['tof']:11.4f}")
    # "coinc frac" is the share of muons entering A that also reach B (scattering, stopping, decay)
    text = "\n".join(summary)
    print(text)
    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        fh.write(text + "\n")

    sim.style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for h, color in zip(SHOW_H, sim.SERIES):
        r = res[h]
        for ax, key, bins in ((a1, "dtA", np.linspace(32, 52, 101)), (a2, "tof", np.linspace(0, 16, 161))):
            y, _ = np.histogram(r[key], bins, weights=r["w"])
            ax.stairs(y / r["w"].sum() / np.diff(bins), bins, color=color, lw=1.6, label=f"h = {h} cm")
    a1.set(yscale="log", xlabel="exit time − entry time in paddle A (ps)", ylabel="probability density (1/ps)",
           title=f"Time to cross one {sim.T_PAD:g} cm paddle")
    a2.set(yscale="log", ylim=(1e-4, None), xlabel="time from paddle A to paddle B (ns)",
           ylabel="probability density (1/ns)", title="Time of flight between the paddles")
    a1.legend()
    a2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "geant4_tof.png"))
    print("figure:", os.path.join(OUT, "geant4_tof.png"))


if __name__ == "__main__":
    main()
