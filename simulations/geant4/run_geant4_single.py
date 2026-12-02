"""Geant4 time of flight at one paddle separation, e.g. Run 2 (136 cm).

Same source sampling and Geant4 application as run_geant4_tof.py. Also builds the "measured" stop - start
time the way muon_tof_sim.py does: A -> B mid-plane time + light transit to each PMT (same end, V_EFF)
+ Gaussian jitter on both channels.

Run:  python3 run_geant4_single.py 136 [muons]      -> output/hits_136.csv, output/geant4_136_tof.png
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import muon_tof_sim as sim              # noqa: E402
import run_geant4_tof as g4             # noqa: E402  (build, write_primaries)
import matplotlib.pyplot as plt         # noqa: E402

h = float(sys.argv[1]) if len(sys.argv) > 1 else 136.0
g4.N = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
tag = f"{h:g}"
os.makedirs(g4.OUT, exist_ok=True)
if not os.path.exists(g4.EXE):
    g4.build()

rng = np.random.default_rng(sim.SEED + int(h))
prim = os.path.join(g4.OUT, f"primaries_{tag}.txt")
hits = os.path.join(g4.OUT, f"hits_{tag}.csv")
g4.write_primaries(h, prim, rng)
P = np.loadtxt(prim)
with open(os.path.join(g4.OUT, f"geant4_{tag}.log"), "w") as log:
    subprocess.run([g4.EXE, tag, str(sim.W_PAD), str(sim.L_PAD), str(sim.T_PAD), prim, hits, str(sim.SEED + int(h))],
                   check=True, stdout=log, stderr=subprocess.STDOUT)
os.remove(prim)

d = np.genfromtxt(hits, delimiter=",", names=True)
m = (d["tinA"] >= 0) & (d["tinB"] >= 0)
w = d["weight"][m]
tof = (0.5 * (d["tinB"] + d["toutB"]) - 0.5 * (d["tinA"] + d["toutA"]))[m]

# PMT light transit, from where the primary line crosses each mid-plane (multiple scattering ignored here)
ev = d["event"][m].astype(int)
start, u = P[ev, 2:5], P[ev, 5:8]
yA = start[:, 1] + (start[:, 2] - h / 2) / -u[:, 2] * u[:, 1]
yB = start[:, 1] + (start[:, 2] + h / 2) / -u[:, 2] * u[:, 1]
dA = sim.L_PAD / 2 - yA
dB = (sim.L_PAD / 2 - yB) if sim.PMT_SAME_END else (sim.L_PAD / 2 + yB)
jit = np.random.default_rng(7).normal(0, sim.SIGMA_JIT * np.sqrt(2), len(tof))
tmeas = tof + (dB - dA) / sim.V_EFF + jit

q = lambda x, p: sim.wquantile(x, w, p)
print(f"h = {h:g} cm, {m.sum()} of {len(d)} muons hit both paddles (rate-weighted {w.sum() / d['weight'].sum():.4f})")
print(f"h/c                         {h / sim.C:.4f} ns")
print(f"A->B TOF   mean {sim.wmean(tof, w):.4f}  sd {sim.wstd(tof, w):.4f}  median {q(tof, .5):.4f}  "
      f"5-95% {q(tof, .05):.3f}-{q(tof, .95):.3f} ns")
print(f"measured   mean {sim.wmean(tmeas, w):.4f}  sd {sim.wstd(tmeas, w):.4f} ns  "
      f"(light transit at {sim.V_EFF} cm/ns + jitter {sim.SIGMA_JIT} ns per channel)")
print(f"mean beta in A {sim.wmean(d['betaA'][m], w):.4f}, mean path in A {sim.wmean(d['pathA'][m], w):.3f} cm")

sim.style()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
b = h / sim.C - 0.05 + 0.01 * np.arange(81)
a1.stairs(np.histogram(tof, b, weights=w)[0] / w.sum() / 0.01, b, fill=True, color=sim.SERIES[0])
a1.axvline(sim.wmean(tof, w), color="k", lw=1, ls="--", label=f"mean {sim.wmean(tof, w):.3f} ns")
a1.axvline(h / sim.C, color=sim.SERIES[1], lw=1, label=f"h/c = {h / sim.C:.3f} ns")
a1.set(title=f"Geant4, h = {h:g} cm: A → B time", xlabel="time (ns)", ylabel="probability density (1/ns)")
a1.legend(frameon=False)
b2 = np.linspace(-6, 16, 89)
a2.stairs(np.histogram(tmeas, b2, weights=w)[0] / w.sum() / np.diff(b2)[0], b2, fill=True, color=sim.SERIES[0])
a2.set(title=f"with light transit + jitter: mean {sim.wmean(tmeas, w):.2f}, σ {sim.wstd(tmeas, w):.2f} ns",
       xlabel="stop − start (ns)", ylabel="probability density (1/ns)")
fig.tight_layout()
out = os.path.join(g4.OUT, f"geant4_{tag}_tof.png")
fig.savefig(out)
print(out)
