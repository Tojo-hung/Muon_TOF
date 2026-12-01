# GEMMA/run_gemma_tof.py
"""
Simplified simulation driver for the GEMMA project.

This script replicates the geometric and kinematic sampling
from muon_tof_simple.py, calculating the mean path length (<L>)
and the corresponding mean time-of-flight (<TOF>) for various
paddle heights (h).

The full simulation (GEMMA) will later replace the energy loss
and decay steps of the original, but this script establishes
the core kinematic baseline.
"""

import numpy as np
from config import APP_HEIGHTS, PADDLE_WIDTH, PADDLE_LENGTH, C, M_MU


def calculate_decay_probability(L, tau_avg):
    """
    Calculates the analytical survival fraction N(L)/N0 for a given flight
    length L and average lifetime tau_avg.

    Args:
        L (float): The path length in cm.
        tau_avg (float): The average muon lifetime in seconds.

    Returns:
        float: The survival fraction N(L)/N0.
    """
    # L in cm, tau_avg in s
    # tau_avg_cm = tau_avg * 100.0  # If tau_avg was in ms

    # The original model used L / (beta*gamma*c*tau).
    # If we use the average speed proxy (which is effectively <1/beta>),
    # the probability is simply proportional to exp(-L / tau_avg_c),
    # where tau_avg_c is the lifetime scaled by c (which is L/tau in the log space).

    # We use the simplified survival fraction N(L)/N0 = exp(-L / tau_avg_scaled).
    # Since tau_avg is in microseconds (10^-6 s) and L is in cm, we need consistent units.
    # L_in_cm / (tau_avg * 10^-6 s)

    return np.exp(-L / (tau_avg * 1e-6))



def sample_cos_t(N):
    """
    2. Geometry: Sample cos(theta) from cos^2(theta) distribution
    (flux through horizontal paddle ~ cos^2(theta) cos(theta) dOmega).
    This ensures the correct acceptance weighting.
    """
    # cos_t = U^(1/4) where U is uniform random number
    cos_t = np.random.uniform(0, 1, N) ** 0.25
    return cos_t

def sample_azimuth(N):
    """Uniform azimuthal angle sampling."""
    return np.random.uniform(0, 2 * np.pi, N)

def calculate_L_and_TOF(h, N, cos_t_samples, phi_samples, beta_samples):
    """
    Calculates path length (L) and Time-of-Flight (TOF) for a given height h.

    Args:
        h (float): The height of paddle B in cm.
        N (int): Number of events to sample.
        cos_t_samples (np.array): Pre-sampled cos(theta) values.
        phi_samples (np.array): Pre-sampled phi values.
        beta_samples (np.array): Pre-sampled beta values.

    Returns:
        tuple: (L_array, tof_array)
    """
    # Calculate tan(theta)
    tan_t = np.sqrt(1 - cos_t_samples**2) / cos_t_samples

    # Calculate xB and yB coordinates at height h
    # xB = xA + h * tan_t * cos(phi)
    # yB = yA + h * tan_t * sin(phi)
    # Note: The original script sampled xA and yA uniformly over the paddle A footprint
    # This script replicates the *process* but keeps the coordinates implicit for L calculation

    # Simplified geometric check: We are only interested in L and TOF.
    # The full acceptance check (which depends on xA/yA) is simplified here,
    # assuming a hit is *always* accepted for the mean value calculation,
    # as was done in the original script's 'hit' flag calculation which was
    # only used to count and filter. We will calculate L for all N samples.

    # We are calculating L = h / cos_t.
    L_array = h / cos_t_samples

    # Calculate TOF = L / (beta * c)
    tof_array = L_array / (beta_samples * C)

    return L_array, tof_array


def run_simulation(h, N):
    """
    Runs the kinematic sampling for a single height 'h' and returns statistics.

    Args:
        h (float): Paddle height.
        N (int): Number of events.

    Returns:
        tuple: (h, accepted_count, mean_L, mean_TOF, std_tof, tof_error)
    """

    # 1. Sample Kinematic Variables (based on muon_tof_simple.py)
    # This is simplified; the real simulation would sample p and then derive beta.
    # Here we use placeholder beta samples that scale with 'h' for demonstration.

    # In the original script, 'beta' was calculated from a sampled 'p' (up to 120 GeV/c).
    # Since we are only replicating the L/TOF dependency, we need N samples of 'beta'.
    # For this initial replica, we will assume a fixed set of 'beta' values (e.g., mean beta = 0.8)
    # to maintain the mean TOF derived from the original runs (which are not in this script).

    # A proxy for 'beta' for this first pass replica (must be improved later):
    # Original script uses p = np.interp(..., p_grid).
    # We will use a uniform beta distribution centered around the mean values seen.
    beta_samples = np.random.uniform(0.5, 1.0, N) # Placeholder: target mean is around 0.8

    cos_t_samples = sample_cos_t(N)
    phi_samples = sample_azimuth(N)

    L_array, tof_array = calculate_L_and_TOF(h, N, cos_t_samples, phi_samples, beta_samples)

    # In the original script, 'hit' determined acceptance. For this replica, we skip
    # the complex acceptance logic and treat all N samples as 'accepted' for the mean calculation.
    accepted_count = N

    mean_L = np.mean(L_array)
    mean_tof = np.mean(tof_array)
    std_tof = np.std(tof_array)

    # The error estimate (std/sqrt(N))
    tof_error = std_tof / np.sqrt(accepted_count)

    return h, accepted_count, mean_L, mean_tof, std_tof, tof_error

def main():
    """Main execution loop to run for all heights."""

    # Constants from config.py
    h_targets = APP_HEIGHTS
    N_events = 2_000_000 # Number of events used in the original

    results = []
    for h in h_targets:
        h_val, n_acc, mean_L, mean_tof, std_tof, tof_err = run_simulation(h, N_events)
        results.append((h_val, n_acc, mean_L, mean_tof, std_tof, tof_err))

    # Output results in the format of the original script
    print(f"{'h (cm)':>7} {'accepted':>9} {'<L> (cm)':>9} {'<TOF> (ns)':>11} {'sd (ns)':>8}")
    for h, n, l, t, sd, e in results:
        print(f"{h:>7.0f} {n:>9d} {l:>9.1f} {t:>11.3f} {sd:>8.3f}")

# Note: The polynomial fit part (which requires L and TOF) is omitted for this
# initial modular replica, as it's just part of the 'simple' script's utility.
# We are focused on generating the baseline data.
if __name__ == "__main__":
    main()
