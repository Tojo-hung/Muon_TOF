# GEMMA/config.py
"""
Configuration constants for the GEMMA simulation.
These values are derived from the original muon_tof_simple.py script
and documented in MC_NOTES.md, which serve as the reference for the
required results.
"""

import numpy as np

# --- Physical Constants ---
M_MU = 0.1056583755  # Muon mass, GeV/c^2 (from mu+ and mu- spectra)
C = 29.9792458        # Speed of light, cm/ns (SI definition)

# --- Geometric Parameters (from muon_tof_simple.py and Sketch&Tables.ipynb) ---
# Paddle B heights in cm.
APP_HEIGHTS = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0])
PADDLE_WIDTH = 20.0    # W, cm
PADDLE_LENGTH = 50.0    # Lp, cm

# --- Simulation Parameters (Tuning targets) ---
# The analytical models for energy loss and decay rates must be tuned to match these.
# Note: These are target parameters, not simulation inputs.
TARGET_TAU_MU_PLUS_US = 2.1969811 # Target lifetime for mu+ in microseconds (from MC_NOTES.md)
TARGET_TAU_MU_MINUS_US = 2.0263   # Target lifetime for mu- in microseconds (from MC_NOTES.md)
TARGET_PMT_SIGMA_NS = 0.25         # PMT/CFD jitter sigma in nanoseconds (from MC_NOTES.md)
