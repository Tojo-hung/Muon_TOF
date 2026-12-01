"""Geant4 paddle A -> B time distribution at every separation. Run after run_geant4_tof.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import muon_tof_sim as sim          # noqa: E402
import matplotlib.pyplot as plt     # noqa: E402

OUT = os.path.join(HERE, "output")
SPAN = 0.5                          # ns shown in every panel
BIN = 0.01                          # ns

sim.style()
fig, axes = plt.subplots(4, 2, figsize=(10, 12), sharey=True)
for ax, h in zip(axes.flat, range(50, 351, 50)):
    d = np.genfromtxt(os.path.join(OUT, f"hits_{h}.csv"), delimiter=",", names=True)
    m = (d["tinA"] >= 0) & (d["tinB"] >= 0)
    w = d["weight"][m]
    t = (0.5 * (d["tinB"] + d["toutB"]) - 0.5 * (d["tinA"] + d["toutA"]))[m]
    start = h / sim.C - 0.05        # just before the light-speed time h/c
    bins = start + BIN * np.arange(round(SPAN / BIN) + 1)
    y = np.histogram(t, bins, weights=w)[0] / w.sum() / BIN
    ax.stairs(y, bins, fill=True, color=sim.SERIES[0])
    ax.set(title=f"h = {h} cm", xlim=(bins[0], bins[-1]), xlabel="time from A to B (ns)",
           ylabel="probability density (1/ns)")
    ax.yaxis.set_tick_params(labelleft=True)
    print(f"h = {h} cm: {w[t > bins[-1]].sum() / w.sum():.1%} later than shown")
axes[3, 1].remove()
fig.tight_layout()
path = os.path.join(OUT, "geant4_ab_tof.png")
fig.savefig(path)
print(path)
