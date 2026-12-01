"""
muon_tof_sim.py  -  Monte Carlo of the two-paddle cosmic-ray muon time-of-flight apparatus (version 2)

Replaces muon_tof_mc.py and muon_tof_simple.py. What changed and why is in SIM_NOTES.md.

For each simulated muon:
  1. momentum p and zenith angle theta come from a JOINT sea-level intensity I(p, theta)
     [default: CAPRICE94 measured vertical spectrum (Kremer 1999) with Reyna's (2006) zenith scaling],
  2. a point is drawn on paddle A and on paddle B, so every muon is a geometric coincidence; the solid
     angle goes into the event weight   w = I(p,theta) cos^2(theta)/r^2 * A_A * A_B / (N g(p)),
  3. it loses energy (Bethe + density effect, checked against the PDG muon tables) in the building
     overburden, paddle A, the air gap and paddle B, using range tables (no step-size error),
  4. the lab time between the paddle mid-planes is the true TOF; the proper time gives exp(-tau/tau0),
  5. the measured TOF adds light transit along each paddle to its PMT and PMT/CFD jitter.

Outputs (figures/v2/):
  fig1_source.png      vertical spectrum of each source model against the CAPRICE94 points, and the
                       momentum dependence of the zenith exponent n in I ~ cos^n(theta)
  fig2_speed.png       speed (beta) distribution of the accepted muons, TOF spectra, <TOF> vs <L> fit
  fig3_rate.png        coincidence rate vs separation: MC, analytic integral, source-model spread
  fig4_decay.png       fraction lost between the paddles (decay in flight, ranging out) and what it
                       would take to turn that into a lifetime
  sim_output.txt       every printed number

Run:  python3 muon_tof_sim.py        (about a minute; needs only numpy and matplotlib)
Units: cm, ns, MeV unless a name says otherwise (momenta of the source models are in GeV/c).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================================================================================================
# 1. CONFIGURATION  -  everything you may need to change is here
# ================================================================================================
HEIGHTS = np.array([50, 100, 150, 200, 250, 300, 350.0])   # separation of paddle mid-planes, cm (notebook)
W_PAD, L_PAD = 38.5, 80.0     # paddle footprint, cm (Sketch&Tables.ipynb, cell 2). L is the PMT axis.
T_PAD = 1.0                   # paddle thickness, cm                         ASSUMED - measure it
OVERBURDEN = 0.0              # concrete above the apparatus, g/cm^2 (vertical). 0 = open sky.
                              # A 20 cm floor slab is 46 g/cm^2.             UNKNOWN - set for your lab
SOURCE_MODEL = "caprice_reyna"   # see SOURCE_MODELS below
P_LO, P_HI = 0.02, 1000.0     # sampled momentum range at the surface, GeV/c (data exist for 0.2-120)
EFF_PADDLE = 1.0              # detection efficiency of each paddle        ASSUMED ideal
V_EFF = 15.0                  # effective light speed along the paddle, cm/ns (literature 12.6-16; measure it)
SIGMA_JIT = 0.25              # PMT + CFD timing jitter per channel, ns     ASSUMED
PMT_SAME_END = True           # both PMTs on the same (+y) end of their paddles, as in apparatus_sketch
T_RUN = 30 * 60.0             # live time per paddle position, s
COINC_WINDOW = 50.0           # TAC range used as the coincidence window, ns (for the accidental rate)
N_EVENTS = 1_000_000          # muons per height for the default model
N_EVENTS_ALT = 300_000        # muons per height for the comparison models and scenarios
SEED = 20261112
OUT_DIR = os.path.join("figures", "v2")

# ================================================================================================
# 2. CONSTANTS
# ================================================================================================
C = 29.9792458                # speed of light, cm/ns (exact)
M_MU = 105.6583755            # muon mass, MeV (PDG 2024)
M_E = 0.51099895              # electron mass, MeV (PDG 2024)
TAU0 = 2196.9811              # muon mean life at rest, ns (PDG 2024)
K_BETHE = 0.307075            # 4 pi N_A r_e^2 m_e c^2, MeV cm^2/mol (PDG)

# Materials: <Z/A>, mean excitation energy I (eV), density (g/cm^3) and Sternheimer density-effect
# parameters, all from the PDG "Atomic and Nuclear Properties" muon tables (Groom, Mokhov, Striganov 2001).
# PVT density is the Eljen EJ-200 datasheet value (PDG lists 1.032 for generic polyvinyltoluene).
MATERIALS = {
    "air":      dict(ZA=0.49919, I=85.7,  rho=1.205e-3, a=0.1091, k=3.3994, x0=1.7418, x1=4.2759, Cbar=10.5961),
    "pvt":      dict(ZA=0.54141, I=64.7,  rho=1.023,    a=0.1610, k=3.2393, x0=0.1464, x1=2.4855, Cbar=3.1997),
    "concrete": dict(ZA=0.50274, I=135.2, rho=2.300,    a=0.0751, k=3.5467, x0=0.1301, x1=3.0466, Cbar=3.9464),
}
# PDG table values used only to validate the stopping-power code: T (MeV) -> ionization dE/dx (MeV cm^2/g)
# and CSDA range (g/cm^2).
PDG_CHECK = {
    "pvt": {10: (7.917, 0.6971), 20: (4.816, 2.389), 40: (3.187, 7.698), 100: (2.237, 31.33),
            300: (1.957, 130.3), 1000: (2.066, 479.2), 10000: (2.433, 4358.0)},
    "air": {10: (7.039, 0.7862), 20: (4.294, 2.686), 40: (2.847, 8.633), 100: (2.013, 35.01),
            300: (1.819, 143.0), 1000: (2.020, 507.7), 10000: (2.627, 4204.0)},
    "concrete": {20: (4.084, 2.835), 100: (1.925, 36.64), 300: (1.711, 150.6), 1000: (1.834, 546.0),
                 10000: (2.197, 4855.0)},
}

# ================================================================================================
# 3. ENERGY LOSS: Bethe formula with density effect, tabulated as range / time-to-stop functions
# ================================================================================================
def stopping_power(T, mat):
    """Mean ionization loss -dE/dx in MeV cm^2/g for a muon of kinetic energy T (MeV).
    PDG 'Passage of particles through matter' eq. (34.5), with Sternheimer's density correction."""
    m = MATERIALS[mat]
    gamma = 1.0 + T / M_MU
    bg2 = gamma**2 - 1.0
    b2 = bg2 / gamma**2
    tmax = 2 * M_E * bg2 / (1 + 2 * gamma * M_E / M_MU + (M_E / M_MU)**2)
    x = 0.5 * np.log10(bg2)
    delta = np.where(x >= m["x1"], 2 * np.log(10) * x - m["Cbar"],
             np.where(x >= m["x0"],
                      2 * np.log(10) * x - m["Cbar"] + m["a"] * np.clip(m["x1"] - x, 0, None)**m["k"], 0.0))
    I = m["I"] * 1e-6
    return K_BETHE * m["ZA"] / b2 * (0.5 * np.log(2 * M_E * bg2 * tmax / I**2) - b2 - 0.5 * delta)

T_GRID = np.geomspace(0.05, 2e6, 24000)        # kinetic-energy grid, MeV

def _trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))

def _cumtrapz(y, x, y0=0.0):
    return y0 + np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])

class Transport:
    """Continuous-slowing-down transport through one material.
       R(T)      = int_0^T dT'/S                 CSDA range, g/cm^2
       Theta(T)  = int_0^T dT'/(S beta c)        lab time to stop, ns g/cm^3
       Pi(T)     = int_0^T dT'/(S beta gamma c)  proper time to stop, ns g/cm^3
    A slab of mass thickness x takes T_in to T_out = R^-1(R(T_in) - x); the lab and proper times spent
    in it are [Theta(T_in) - Theta(T_out)]/rho and [Pi(T_in) - Pi(T_out)]/rho. No step-size error."""
    def __init__(self, mat):
        self.rho = MATERIALS[mat]["rho"]
        S = stopping_power(T_GRID, mat)
        g = 1.0 + T_GRID / M_MU
        bg = np.sqrt(g**2 - 1.0)
        beta = bg / g
        # below the first grid point S ~ 1/beta^2 ~ 1/T, so R(T0) = T0/(2 S0); the other two are negligible
        self.R = _cumtrapz(1.0 / S, T_GRID, y0=T_GRID[0] / (2 * S[0]))
        self.Th = _cumtrapz(1.0 / (S * beta * C), T_GRID)
        self.Pi = _cumtrapz(1.0 / (S * bg * C), T_GRID)

    def cross(self, T_in, length_cm):
        """Muons with kinetic energy T_in (MeV, array) cross `length_cm` (array) of the material.
        Returns T_out, lab time (ns), proper time (ns), and a mask of muons that stopped inside."""
        r_in = np.interp(T_in, T_GRID, self.R)
        r_out = r_in - length_cm * self.rho
        stopped = r_out <= self.R[0]
        T_out = np.where(stopped, 0.0, np.interp(np.maximum(r_out, self.R[0]), self.R, T_GRID))
        th_out = np.where(stopped, 0.0, np.interp(T_out, T_GRID, self.Th))
        pi_out = np.where(stopped, 0.0, np.interp(T_out, T_GRID, self.Pi))
        t_lab = (np.interp(T_in, T_GRID, self.Th) - th_out) / self.rho
        t_prop = (np.interp(T_in, T_GRID, self.Pi) - pi_out) / self.rho
        return T_out, t_lab, t_prop, stopped

TR = {name: Transport(name) for name in MATERIALS}

# ================================================================================================
# 4. SOURCE MODELS: differential intensity I(p, cos theta) in cm^-2 s^-1 sr^-1 (GeV/c)^-1
# ================================================================================================
# CAPRICE94, Kremer et al., PRL 83, 4241 (1999), Table I, measured at Lynn Lake (360 m, 1000 g/cm^2):
# mean momentum of the bin (GeV/c), mu+ flux, mu- flux in (GeV/c m^2 sr s)^-1
CAPRICE94 = np.array([
    [0.25, 14.0, 11.0], [0.35, 16.8, 13.6], [0.47, 17.2, 14.4], [0.62, 16.6, 13.5],
    [0.78, 15.6, 13.3], [0.92, 14.8, 12.1], [1.1, 13.0, 11.0], [1.3, 12.0, 10.1],
    [1.5, 10.2, 8.7], [1.84, 9.1, 7.3], [2.49, 6.6, 5.20], [3.49, 4.12, 3.38],
    [4.78, 2.53, 1.98], [6.21, 1.61, 1.25], [8.37, 0.90, 0.69], [12.42, 0.389, 0.309],
    [18.85, 0.138, 0.108], [26.68, 0.063, 0.046], [36.69, 0.028, 0.019], [51.47, 9.9e-3, 7.1e-3],
    [72.08, 3.6e-3, 3.0e-3], [100.96, 1.4e-3, 1.2e-3],
])
# total (statistical + systematic) errors on the mu+ and mu- columns, same units, same table
CAPRICE94_ERR = np.array([
    [2, 1], [0.8, 0.7], [0.5, 0.4], [0.4, 0.3], [0.4, 0.3], [0.3, 0.3], [0.3, 0.3], [0.3, 0.2], [0.2, 0.2],
    [0.2, 0.1], [0.1, 0.09], [0.07, 0.06], [0.05, 0.04], [0.03, 0.03], [0.02, 0.01], [0.008, 0.007],
    [0.004, 0.003], [0.003, 0.002], [0.001, 0.001], [7e-4, 6e-4], [3e-4, 3e-4], [2e-4, 2e-4],
])
_LP = np.log(CAPRICE94[:, 0])
_LF = np.log((CAPRICE94[:, 1] + CAPRICE94[:, 2]) * 1e-4)        # -> cm^-2

def _loglog(lp, xs, ys):
    """Linear interpolation in log-log, with power-law extrapolation above the last point."""
    out = np.interp(lp, xs, ys)
    hi = lp > xs[-1]
    out = np.where(hi, ys[-1] + (lp - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]), out)
    return out

def _range_slope(p):
    """dR/dp in air, up to a constant: beta / S(p). A flat differential range spectrum means I(p) ~ dR/dp."""
    E = np.sqrt((p * 1e3)**2 + M_MU**2)
    return (p * 1e3 / E) / stopping_power(E - M_MU, "air")

def iv_caprice(p):
    """Measured vertical intensity mu+ + mu-. The data cover 0.2-120 GeV/c.
    Above the last point: power-law extrapolation of the last two points.
    Below the first point (0.25 GeV/c): the differential RANGE spectrum is taken as flat, i.e. the number
    of muons stopping per g/cm^2 stays what it is at 0.25 GeV/c (5.0e-6 g^-1 s^-1 sr^-1), so
    I(p) = I(0.25) (dR/dp)(p) / (dR/dp)(0.25). This is an assumption, flagged in the output."""
    p = np.asarray(p, float)
    p0 = CAPRICE94[0, 0]
    hi = np.exp(_loglog(np.log(np.maximum(p, p0)), _LP, _LF))
    lo = np.exp(_LF[0]) * _range_slope(np.minimum(p, p0)) / _range_slope(np.array(p0))
    return np.where(p < p0, lo, hi)

def frac_plus_caprice(p):
    """mu+ fraction of the vertical intensity at momentum p (clamped outside the table)."""
    f = CAPRICE94[:, 1] / (CAPRICE94[:, 1] + CAPRICE94[:, 2])
    return np.interp(np.log(p), _LP, f)

def i_caprice_reyna(p, c):
    """Reyna (2006) scaling I(p,theta) = cos^3(theta) I_V(p cos theta), applied to the CAPRICE94 vertical
    spectrum. Reyna validated the scaling for p > 1 GeV/c; below that it is an extrapolation."""
    return c**3 * iv_caprice(p * c)

def i_caprice_cos2(p, c):
    """Same vertical spectrum with the textbook momentum-independent cos^2 (Rossi 1948). This is what
    muon_tof_mc.py used."""
    return c**2 * iv_caprice(p)

def i_reyna_bugaev(p, c):
    """Reyna (2006) eq. 2-3 with his refit of the Bugaev form. Fitted for p > 1 GeV/c only."""
    z = p * c
    lz = np.log10(z)
    return c**3 * 0.00253 * z**(-(0.2455 + 1.288 * lz - 0.2555 * lz**2 + 0.0209 * lz**3))

def i_guan(p, c):
    """Modified Gaisser formula, Guan et al. (2015), eq. 2-3. Their E is taken as total energy (GeV);
    dI/dp = (dI/dE) beta."""
    E = np.sqrt(p**2 + (M_MU * 1e-3)**2)
    P1, P2, P3, P4, P5 = 0.102573, -0.068287, 0.958633, 0.0407253, 0.817285
    cs = np.sqrt((c**2 + P1**2 + P2 * c**P3 + P4 * c**P5) / (1 + P1**2 + P2 + P4))
    dIdE = (0.14 * (E * (1 + 3.64 / (E * cs**1.29)))**-2.7
            * (1 / (1 + 1.1 * E * cs / 115.0) + 0.054 / (1 + 1.1 * E * cs / 850.0)))
    return dIdE * p / E

def i_shukla(p, c):
    """Shukla & Sankrith (2018), eq. 10 with the sea-level (Tsukuba) parameters. Their E is used as
    momentum (the paper does not distinguish). The angular factor is separable: ~cos^(n-1) = cos^2.01."""
    I0, n, E0, eps, Ec, Rd = 70.7e-4, 3.01, 4.29, 854.0, 0.5, 174.0
    D = np.sqrt(Rd**2 * c**2 + 2 * Rd + 1) - Rd * c
    return I0 * (n - 1) * (E0 + Ec)**(n - 1) * (E0 + p)**-n / (1 + p / eps) * D**-(n - 1)

SOURCE_MODELS = {
    "caprice_reyna": (i_caprice_reyna, "CAPRICE94 data × Reyna scaling"),
    "caprice_cos2":  (i_caprice_cos2,  "CAPRICE94 data × cos²θ"),
    "guan":          (i_guan,          "Guan 2015 (modified Gaisser)"),
    "shukla":        (i_shukla,        "Shukla 2018"),
    "reyna_bugaev":  (i_reyna_bugaev,  "Reyna 2006 fit (p > 1 GeV/c only)"),
}

P_GRID = np.geomspace(P_LO, P_HI, 6000)        # GeV/c

def vertical_integral(model, p_min, p_max=P_HI):
    """Integral vertical intensity above p_min, cm^-2 s^-1 sr^-1."""
    p = np.geomspace(p_min, p_max, 4000)
    return _trapz(SOURCE_MODELS[model][0](p, 1.0), p)

def horizontal_flux(model, p_min=P_LO):
    """Flux through a horizontal surface from the upper hemisphere, cm^-2 s^-1:
       J = 2 pi int_0^1 dc  c  int dp I(p, c)."""
    f = SOURCE_MODELS[model][0]
    p = np.geomspace(p_min, P_HI, 1500)
    cg = (np.arange(400) + 0.5) / 400
    inner = np.array([_trapz(f(p, ci), p) for ci in cg])
    return 2 * np.pi * np.sum(inner * cg) / 400

def zenith_exponent(model, p):
    """n(p) = d ln I / d ln cos(theta) at the vertical, i.e. I(p,theta) ~ cos^n(theta) locally."""
    f = SOURCE_MODELS[model][0]
    c1, c2 = 1.0, 0.95
    return np.log(f(p, c1) / f(p, c2)) / np.log(c1 / c2)

# ================================================================================================
# 5. GEOMETRY: analytic acceptance of two identical, aligned rectangles
# ================================================================================================
def acceptance_cosn(h, n=2.0, W=W_PAD, L=L_PAD, m=700):
    """G_n(h) = int dA_A int dA_B cos^(n+2)(theta)/r^2  in cm^2 sr, for I(theta) = I_V cos^n(theta).
    The 4-D integral reduces to 2-D over the offset (dx, dy) with the overlap weight (W-|dx|)(L-|dy|):
       G_n = int_-W^W int_-L^L (W-|dx|)(L-|dy|) h^(n+2) / (h^2+dx^2+dy^2)^((n+4)/2) ddx ddy
    Also returns the flux-weighted mean slant path <L> = <h/cos(theta)>."""
    dx = ((np.arange(m) + 0.5) / m * 2 - 1) * W
    dy = ((np.arange(m) + 0.5) / m * 2 - 1) * L
    DX, DY = np.meshgrid(dx, dy, indexing="ij")
    r2 = h**2 + DX**2 + DY**2
    integrand = (W - np.abs(DX)) * (L - np.abs(DY)) * h**(n + 2) / r2**((n + 4) / 2)
    cell = (2 * W / m) * (2 * L / m)
    G = integrand.sum() * cell
    return G, (integrand * np.sqrt(r2)).sum() * cell / G

# ================================================================================================
# 6. THE MONTE CARLO
# ================================================================================================
def wmean(x, w):
    return np.sum(x * w) / np.sum(w)

def wstd(x, w):
    m = wmean(x, w)
    return np.sqrt(np.sum(w * (x - m)**2) / np.sum(w))

def wquantile(x, w, q):
    i = np.argsort(x)
    cw = np.cumsum(w[i])
    return np.interp(np.asarray(q) * cw[-1], cw, x[i])

def simulate(model=SOURCE_MODEL, n=N_EVENTS, overburden=OVERBURDEN, seed=SEED, heights=HEIGHTS,
             keep_events=False):
    """Run the Monte Carlo for every separation in `heights`. Returns a list of dicts (one per height)."""
    rng = np.random.default_rng(seed)
    f_int = SOURCE_MODELS[model][0]
    # --- momentum: importance-sample from the vertical spectrum of the model -------------------------
    iv = f_int(P_GRID, 1.0)
    cdf = _cumtrapz(iv, P_GRID)
    p = np.interp(rng.random(n) * cdf[-1], cdf, P_GRID)          # GeV/c, at the surface (open sky)
    g_p = f_int(p, 1.0) / cdf[-1]                                # sampling density, (GeV/c)^-1
    # --- positions on the two paddles (the same random numbers are reused at every height) -----------
    xA, yA = (rng.random(n) - 0.5) * W_PAD, (rng.random(n) - 0.5) * L_PAD
    xB, yB = (rng.random(n) - 0.5) * W_PAD, (rng.random(n) - 0.5) * L_PAD
    jit = rng.normal(0.0, SIGMA_JIT * np.sqrt(2.0), n)           # two channels in quadrature
    u_charge = rng.random(n)
    area2 = (W_PAD * L_PAD)**2
    T_surf = np.sqrt((p * 1e3)**2 + M_MU**2) - M_MU              # MeV

    results = []
    for h in heights:
        r = np.sqrt(h**2 + (xB - xA)**2 + (yB - yA)**2)
        cos_t = h / r
        # event weight = contribution to the coincidence rate in s^-1 (geometry and flux only)
        w = f_int(p, cos_t) * cos_t**2 / r**2 * area2 / (n * g_p)
        # --- transport ---------------------------------------------------------------------------------
        T, _, _, s_ob = TR["concrete"].cross(T_surf, overburden / MATERIALS["concrete"]["rho"] / cos_t)
        half = 0.5 * T_PAD / cos_t
        T_A, _, _, s0 = TR["pvt"].cross(T, half)                 # top half of A: before the start signal
        T1, t1, tp1, s1 = TR["pvt"].cross(T_A, half)             # bottom half of A
        T2, t2, tp2, s2 = TR["air"].cross(T1, (h - T_PAD) / cos_t)
        T3, t3, tp3, s3 = TR["pvt"].cross(T2, half)              # top half of B, up to the stop signal
        start = ~(s_ob | s0)                                     # gives a start pulse in A
        reach = start & ~(s1 | s2 | s3)                          # ... and reaches the mid-plane of B
        tof = t1 + t2 + t3                                       # lab time between mid-planes, ns
        t_prop = tp1 + tp2 + tp3                                 # proper time between mid-planes, ns
        surv = np.exp(-t_prop / TAU0)
        w_start = w * start                                      # would coincide with no loss and no decay
        w_reach = w * reach                                      # after ranging out
        w_coinc = w_reach * surv * EFF_PADDLE**2                 # after decay in flight and efficiency
        # --- kinematics at the mid-plane of A -------------------------------------------------------------
        gam = 1.0 + T_A / M_MU
        bg = np.sqrt(np.maximum(gam**2 - 1.0, 1e-12))
        beta = bg / gam
        # --- measured time: light transit to the PMT at the +y end of each paddle, plus jitter ---------
        dA = L_PAD / 2 - yA
        dB = (L_PAD / 2 - yB) if PMT_SAME_END else (L_PAD / 2 + yB)
        t_meas = tof + (dB - dA) / V_EFF + jit
        ok = reach
        wc = w_coinc[ok]
        res = dict(
            h=h, model=model,
            rate=w_coinc.sum(), rate_err=np.sqrt(np.sum(w_coinc**2)),
            rate_geom=w_start.sum(), rate_reach=w_reach.sum(),
            ess=w_coinc.sum()**2 / np.sum(w_coinc**2),
            loss_range=1 - w_reach.sum() / w_start.sum(),
            loss_decay=1 - np.sum(w_reach * surv) / w_reach.sum(),
            L=wmean(r[ok], wc), theta=np.degrees(wmean(np.arccos(cos_t[ok]), wc)),
            tof=wmean(tof[ok], wc), tof_sd=wstd(tof[ok], wc),
            tmeas=wmean(t_meas[ok], wc), tmeas_sd=wstd(t_meas[ok], wc),
            inv_beta=wmean(1 / beta[ok], wc), beta_mean=wmean(beta[ok], wc),
            L_over_bg=wmean((r / bg)[ok], w_reach[ok]),          # <L/(beta gamma)>, cm
            inv_bg=wmean(1 / bg[ok], w_reach[ok]),
            gamma_mean=wmean(gam[ok], wc), gamma_med=float(wquantile(gam[ok], wc, 0.5)),
            p_mean=wmean(bg[ok], wc) * M_MU * 1e-3, p_med=float(wquantile(bg[ok], wc, 0.5)) * M_MU * 1e-3,
            beta_q=wquantile(beta[ok], wc, [0.01, 0.05, 0.25, 0.5, 0.75]),
            dE=wmean((T_A - T3)[ok], wc),
            frac_ext=np.sum(w_coinc[p < 0.2]) / w_coinc.sum(),   # share from the extrapolated region
        )
        if model.startswith("caprice"):
            fp = frac_plus_caprice(p * (cos_t if model == "caprice_reyna" else 1.0))
            res["charge_ratio"] = np.sum(w_coinc * fp) / np.sum(w_coinc * (1 - fp))
        if keep_events:
            res["events"] = dict(w=wc, beta=beta[ok], tof=tof[ok], t_meas=t_meas[ok], L=r[ok],
                                 gamma=gam[ok], cos=cos_t[ok])
        results.append(res)
    return results

def col(results, key):
    return np.array([r[key] for r in results])

def line_fit(x, y, sig):
    """Weighted straight-line fit y = a + b x. Returns a, b, sigma_b."""
    wt = 1.0 / sig**2
    S, Sx, Sy = wt.sum(), (wt * x).sum(), (wt * y).sum()
    Sxx, Sxy = (wt * x * x).sum(), (wt * x * y).sum()
    d = S * Sxx - Sx**2
    return (Sxx * Sy - Sx * Sxy) / d, (S * Sxy - Sx * Sy) / d, np.sqrt(S / d)

# ================================================================================================
# 7. MAIN
# ================================================================================================
class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout
    def write(self, s):
        self.out.write(s); self.f.write(s)
    def flush(self):
        self.out.flush(); self.f.flush()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sys.stdout = Tee(os.path.join(OUT_DIR, "sim_output.txt"))
    rng = np.random.default_rng(SEED + 1)
    A_pad = W_PAD * L_PAD
    print(f"paddles {W_PAD} x {L_PAD} x {T_PAD} cm, overburden {OVERBURDEN} g/cm^2, source '{SOURCE_MODEL}', "
          f"{N_EVENTS:,} muons per height\n")

    # ---------------------------------------------------------------------------------------------
    # A. Validation of the ingredients
    # ---------------------------------------------------------------------------------------------
    print("A1. Stopping power and CSDA range vs PDG muon tables (Groom, Mokhov, Striganov 2001)")
    print(f"{'material':>9} {'T (MeV)':>8} {'dE/dx':>7} {'PDG':>7} {'diff %':>7} {'range':>9} {'PDG':>9} {'diff %':>7}")
    for mat, tab in PDG_CHECK.items():
        for T, (s_pdg, r_pdg) in tab.items():
            s = float(stopping_power(np.array([float(T)]), mat)[0])
            rr = float(np.interp(T, T_GRID, TR[mat].R))
            print(f"{mat:>9} {T:8d} {s:7.3f} {s_pdg:7.3f} {100*(s/s_pdg-1):7.2f} {rr:9.3f} {r_pdg:9.3f} "
                  f"{100*(rr/r_pdg-1):7.2f}")

    print("\nA2. Source models: integral intensities (m^-2 s^-1 sr^-1 and m^-2 s^-1)")
    print("    references: PDG I_V(p > 1 GeV/c) ~ 70; Rossi 1948 hard component I_V = 83; "
          "PDG 'about 1 per cm^2 per minute' = 167 through a horizontal surface")
    print(f"{'model':>15} {'I_V(>1)':>8} {'I_V(>0.35)':>11} {'I_V(>0.2)':>10} {'I_V(all)':>10} "
          f"{'J_horiz(all)':>14} {'n_eff':>6}")
    src = {}
    for name in SOURCE_MODELS:
        iv1, iv35, iv2, iv01 = (vertical_integral(name, x) * 1e4 for x in (1.0, 0.35, 0.2, P_LO))
        J = horizontal_flux(name) * 1e4
        src[name] = dict(iv1=iv1, iv01=iv01, J=J)
        # n_eff from J = 2 pi I_V / (n + 2)
        print(f"{name:>15} {iv1:8.1f} {iv35:11.1f} {iv2:10.1f} {iv01:10.1f} {J:14.1f} "
              f"{2*np.pi*iv01/J - 2:6.2f}")

    print("\nA3. Geometry: Monte Carlo vs the analytic acceptance integral (cos^2 source, no matter, no decay)")
    iv_c2 = vertical_integral("caprice_cos2", P_LO)
    chk = simulate("caprice_cos2", n=N_EVENTS_ALT, overburden=0.0, seed=SEED + 7)
    print(f"{'h (cm)':>7} {'G_2 (cm^2 sr)':>14} {'<L> analytic':>13} {'<L> MC':>8} {'I_V G_2 (/s)':>13} "
          f"{'MC geom (/s)':>13} {'MC/analytic':>12}")
    for r in chk:
        G, Lm = acceptance_cosn(r["h"], 2.0)
        # 'rate_geom' includes only the muons that give a start pulse; compare the raw weights instead
        print(f"{r['h']:7.0f} {G:14.2f} {Lm:13.2f} {r['L']:8.2f} {iv_c2*G:13.4f} {r['rate_geom']:13.4f} "
              f"{r['rate_geom']/(iv_c2*G):12.4f}")
    print("    (the notebook's cos^2 table gives G = 1681.23, 698.11, ..., 75.05 cm^2 sr for the same paddles)")

    # ---------------------------------------------------------------------------------------------
    # B. Default simulation
    # ---------------------------------------------------------------------------------------------
    res = simulate(keep_events=True)
    h = col(res, "h")
    R, Lm = col(res, "rate"), col(res, "L")
    N_exp = R * T_RUN
    J0 = horizontal_flux(SOURCE_MODEL)
    R_single = J0 * A_pad * EFF_PADDLE
    R_acc = 2 * COINC_WINDOW * 1e-9 * R_single**2
    print(f"\nB1. Rates ({SOURCE_MODELS[SOURCE_MODEL][1]})")
    print(f"    single-paddle muon rate (open sky, all directions): {R_single:.1f} /s; "
          f"accidental coincidences in a {COINC_WINDOW:.0f} ns window: {R_acc:.2e} /s")
    print(f"{'h':>5} {'<theta>':>8} {'<L>':>7} {'rate (/s)':>10} {'MC err':>8} {'/min':>8} "
          f"{'N in run':>9} {'mu+/mu-':>8} {'p<0.2 share':>12}")
    for r, n_ in zip(res, N_exp):
        print(f"{r['h']:5.0f} {r['theta']:8.2f} {r['L']:7.2f} {r['rate']:10.4f} {r['rate_err']:8.4f} "
              f"{r['rate']*60:8.1f} {n_:9.0f} {r.get('charge_ratio', float('nan')):8.3f} {r['frac_ext']:12.4f}")

    print("\nB2. Speeds of the muons that make a coincidence (at the mid-plane of paddle A)")
    print(f"{'h':>5} {'<p> GeV/c':>10} {'median p':>9} {'<beta>':>8} {'c/<1/beta>':>11} "
          f"{'beta: 1%':>9} {'5%':>7} {'25%':>7} {'50%':>7} {'<gamma>':>8} {'med gamma':>10}")
    for r in res:
        q = r["beta_q"]
        print(f"{r['h']:5.0f} {r['p_mean']:10.2f} {r['p_med']:9.2f} {r['beta_mean']:8.4f} {1/r['inv_beta']:11.4f} "
              f"{q[0]:9.4f} {q[1]:7.4f} {q[2]:7.4f} {q[3]:7.4f} {r['gamma_mean']:8.1f} {r['gamma_med']:10.1f}")

    print("\nB3. Time of flight")
    print(f"{'h':>5} {'<L>':>7} {'<TOF> true':>11} {'sd true':>8} {'<TOF> meas':>11} {'sd meas':>8} "
          f"{'err of mean in run':>19} {'dE (MeV)':>9}")
    t_true, t_meas, sd_meas = col(res, "tof"), col(res, "tmeas"), col(res, "tmeas_sd")
    err_mean = sd_meas / np.sqrt(N_exp)
    for r, e in zip(res, err_mean):
        print(f"{r['h']:5.0f} {r['L']:7.2f} {r['tof']:11.4f} {r['tof_sd']:8.4f} {r['tmeas']:11.4f} "
              f"{r['tmeas_sd']:8.3f} {e:19.4f} {r['dE']:9.2f}")
    a, b, sb = line_fit(Lm, t_meas, err_mean)
    v_fit, v_err = 1 / b, sb / b**2
    a_h, b_h, _ = line_fit(h, t_meas, err_mean)
    v_harm = 1 / wmean(col(res, "inv_beta"), N_exp)
    print(f"    fit <TOF> vs <L>:  v = {v_fit:.3f} +- {v_err:.3f} cm/ns = ({v_fit/C:.4f} +- {v_err/C:.4f}) c "
          f"for {T_RUN/60:.0f} min per position (offset {a:+.4f} ns)")
    print(f"    expected from the spectrum, c/<1/beta> = {v_harm:.4f} c")
    print(f"    same fit against h instead of <L>: v = {1/b_h/C:.4f} c  (path-length bias {100*(1/b_h/v_fit-1):+.2f} %)")
    v2 = (Lm[-1] - Lm[0]) / (t_meas[-1] - t_meas[0])
    v2e = v2 * np.hypot(err_mean[0], err_mean[-1]) / (t_meas[-1] - t_meas[0])
    print(f"    two-position method (MIT eq. 11), 50 and 350 cm: v = ({v2/C:.4f} +- {v2e/C:.4f}) c")

    # pseudo-experiment: draw Poisson(N_exp) events from the weighted sample at each height
    pseudo = {}
    for r, n_ in zip(res, N_exp):
        ev = r["events"]
        k = rng.poisson(n_)
        idx = rng.choice(len(ev["w"]), size=k, p=ev["w"] / ev["w"].sum())
        pseudo[r["h"]] = ev["t_meas"][idx]
    pm = np.array([pseudo[x].mean() for x in h])
    pe = np.array([pseudo[x].std(ddof=1) / np.sqrt(len(pseudo[x])) for x in h])
    _, bp, sbp = line_fit(Lm, pm, pe)
    print(f"    one simulated run (Poisson counts): v = ({1/bp/C:.4f} +- {sbp/bp**2/C:.4f}) c")

    # ---------------------------------------------------------------------------------------------
    # C. What the change of flux with separation says about the lifetime
    # ---------------------------------------------------------------------------------------------
    d_dec, d_rng = col(res, "loss_decay"), col(res, "loss_range")
    LoBG = col(res, "L_over_bg")
    theory = LoBG / (C * TAU0)
    tau_closure = LoBG / (C * -np.log(1 - d_dec))
    print("\nC1. Fraction of geometric coincidences lost between the paddle mid-planes")
    print(f"{'h':>5} {'decay (ppm)':>12} {'theory <L/bg>/(c tau0)':>23} {'tau recovered (ns)':>19} "
          f"{'ranged out (ppm)':>17} {'<1/(beta gamma)>':>17}")
    for r, th, tc in zip(res, theory, tau_closure):
        print(f"{r['h']:5.0f} {r['loss_decay']*1e6:12.1f} {th*1e6:23.1f} {tc:19.1f} {r['loss_range']*1e6:17.1f} "
              f"{r['inv_bg']:17.4f}")
    ibg = wmean(col(res, "inv_bg"), N_exp)
    gam_mean = res[3]["gamma_mean"]
    print(f"    lab-frame mean life of the accepted muons: <gamma> tau0 = {gam_mean*TAU0/1e3:.0f} us "
          f"(median {res[3]['gamma_med']*TAU0/1e3:.0f} us); rest value {TAU0/1e3:.4f} us")
    print(f"    decay length c tau0 / <1/(beta gamma)> = {C*TAU0/ibg/1e5:.2f} km; "
          f"separation for a 1 % decay loss = {0.01*C*TAU0/ibg/100:.0f} m, for 10 % = {0.1*C*TAU0/ibg/100:.0f} m")

    # statistical reach: fit the amplitude s of the known decay shape, ln N_i = a - s*delta_i
    def amp_var(rate, delta):
        dbar = np.sum(rate * delta) / rate.sum()
        return 1.0 / np.sum(rate * (delta - dbar)**2)            # variance of s for 1 s per position
    var1 = amp_var(R, d_dec)
    t3 = 9 * var1                                               # seconds per position for 3 sigma
    print("\nC2. Can the decay be seen in counts vs separation? (fit of the decay amplitude, free normalisation)")
    print(f"    signal: decay loss changes by {(d_dec[-1]-d_dec[0])*1e6:.0f} ppm between 50 and 350 cm")
    print(f"    live time for a 3 sigma detection: {t3:.2e} s per position = {t3*len(h)/3.156e7:.0f} years in total")
    print(f"    live time for a 10 % lifetime measurement: {100*var1*len(h)/3.156e7:.0f} years in total")

    # systematic biases on the fitted amplitude s (true value 1) from small acceptance errors
    def amp_bias(eps):
        dbar = np.sum(R * d_dec) / R.sum()
        return -np.sum(R * (d_dec - dbar) * eps) / np.sum(R * (d_dec - dbar)**2)
    G0 = np.array([acceptance_cosn(x, 2.0)[0] for x in h])
    eps_h = np.log(np.array([acceptance_cosn(x + 0.1, 2.0)[0] for x in h]) / G0)
    eps_w = np.log(np.array([acceptance_cosn(x, 2.0, W=W_PAD + 0.1)[0] for x in h]) / G0)
    eps_n = np.log(np.array([acceptance_cosn(x, 2.1)[0] for x in h]) / G0)
    print("    bias on the fitted decay amplitude (1 = true lifetime) from acceptance errors:")
    for lab, e in (("every separation 1 mm larger than believed", eps_h),
                   ("paddle width 1 mm larger than believed", eps_w),
                   ("zenith exponent 2.1 instead of 2.0", eps_n),
                   ("muons stopping in the air gap ignored", d_rng - d_rng[0])):
        print(f"      {lab:<45} ln-rate shift 50->350 cm: {(e[-1]-e[0])*1e6:+9.0f} ppm   amplitude bias {amp_bias(e):+8.1f}")

    # ---------------------------------------------------------------------------------------------
    # D. Source-model and overburden comparison
    # ---------------------------------------------------------------------------------------------
    print("\nD. Sensitivity to the source model and to the overburden")
    print(f"{'case':>34} {'R(50) /s':>9} {'R(350) /s':>10} {'R350/R50':>9} {'v_fit/c':>8} "
          f"{'beta 5%':>8} {'decay 350 (ppm)':>16} {'stopped 50 / 350 (ppm)':>23}")
    alt = {}
    cases = [(m, 0.0) for m in SOURCE_MODELS] + [(SOURCE_MODEL, 46.0), (SOURCE_MODEL, 100.0), (SOURCE_MODEL, 200.0)]
    for m, ob in cases:
        rr = res if (m == SOURCE_MODEL and ob == OVERBURDEN) else simulate(m, n=N_EVENTS_ALT, overburden=ob,
                                                                             seed=SEED + 3)
        key = f"{m}" + (f" + {ob:.0f} g/cm2 concrete" if ob else "")
        alt[key] = rr
        e_ = col(rr, "tmeas_sd") / np.sqrt(col(rr, "rate") * T_RUN)
        _, b_, _ = line_fit(col(rr, "L"), col(rr, "tof"), e_)
        print(f"{key:>34} {rr[0]['rate']:9.3f} {rr[-1]['rate']:10.4f} {rr[-1]['rate']/rr[0]['rate']:9.5f} "
              f"{1/b_/C:8.4f} {rr[3]['beta_q'][1]:8.4f} {rr[-1]['loss_decay']*1e6:16.0f} "
              f"{rr[0]['loss_range']*1e6:12.0f} /{rr[-1]['loss_range']*1e6:6.0f}")
    ref = np.log(R / R[0])
    for key in ("caprice_cos2", "guan", "shukla"):
        e = np.log(col(alt[key], "rate") / alt[key][0]["rate"]) - ref
        print(f"    {key:>14} vs default: ln-rate shift 50->350 cm {e[-1]*1e6:+8.0f} ppm, amplitude bias {amp_bias(e):+7.1f}")

    make_figures(res, alt, pseudo, src, dict(a=a, b=b, v_fit=v_fit, v_err=v_err, v_harm=v_harm, t3=t3,
                                             eps_h=eps_h, eps_n=eps_n, N_exp=N_exp, err_mean=err_mean))
    print(f"\nfigures and this log are in {OUT_DIR}/")

# ================================================================================================
# 8. FIGURES
# ================================================================================================
INK, INK2, GRID_C, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]       # fixed categorical order
MODEL_COLOR = dict(zip(SOURCE_MODELS, SERIES))
BLUES = ["#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # sequential, one hue

def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10.5, "mathtext.fontset": "dejavuserif",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "legend.frameon": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })

def make_figures(res, alt, pseudo, src, fit):
    style()
    h = col(res, "h")
    # ---- Fig 1: source models ---------------------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    p = np.geomspace(0.03, 300, 500)
    for name, (f, label) in SOURCE_MODELS.items():
        if name == "caprice_cos2":
            continue                                             # same vertical spectrum as caprice_reyna
        a1.plot(p, f(p, 1.0) * 1e4, color=MODEL_COLOR[name], label=label,
                ls="--" if name == "reyna_bugaev" else "-", lw=1.6)
    err = np.hypot(CAPRICE94_ERR[:, 0], CAPRICE94_ERR[:, 1])
    a1.errorbar(CAPRICE94[:, 0], CAPRICE94[:, 1] + CAPRICE94[:, 2], err, fmt="o", ms=5, color=INK, mfc=SURF,
                mew=1.2, elinewidth=1, label="CAPRICE94 data (μ⁺ + μ⁻)", zorder=5)
    a1.axvspan(0.03, 0.2, color=GRID_C, alpha=0.7, lw=0)
    a1.text(0.033, 0.0013, "no data:\nextrapolated", fontsize=8, color=INK2, va="bottom")
    a1.set(xscale="log", yscale="log", xlim=(0.03, 300), ylim=(1e-3, 60),
           xlabel="momentum p (GeV/c)", ylabel=r"vertical intensity (m$^{-2}$ s$^{-1}$ sr$^{-1}$ (GeV/c)$^{-1}$)",
           title="Vertical muon spectrum at sea level")
    a1.legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0.16, 0.02))
    for name in ("caprice_reyna", "caprice_cos2", "guan", "shukla"):
        n_p = zenith_exponent(name, p)
        if name == "caprice_reyna":                              # the data are joined by straight segments in
            k = 41                                               # log-log, which makes n(p) a staircase; show a
            n_p = np.convolve(np.pad(n_p, k // 2, mode="edge"), np.ones(k) / k, "valid")   # running mean (0.3 decade)
        a2.plot(p, n_p, color=MODEL_COLOR[name], lw=1.6, ls="--" if name == "shukla" else "-",
                label=SOURCE_MODELS[name][1] + (" (smoothed)" if name == "caprice_reyna" else ""))
    a2.axhline(2, color=INK2, lw=0.8, ls=":")
    a2.set(xscale="log", xlim=(0.03, 300), ylim=(-0.5, 6.5), xlabel="momentum p (GeV/c)",
           ylabel=r"zenith exponent $n$ in $I \propto \cos^n\theta$",
           title="Low-momentum muons are more vertical")
    a2.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_source.png"))
    plt.close(fig)

    # ---- Fig 2: speeds and TOF --------------------------------------------------------------------
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
    ev = res[3]["events"]                                        # h = 200 cm
    edges = np.geomspace(1e-5, 0.6, 60)
    hist, _ = np.histogram(1 - ev["beta"], edges, weights=ev["w"])
    a1.stairs(hist / hist.sum(), edges, color=SERIES[0], lw=1.6, fill=True, alpha=0.25)
    a1.stairs(hist / hist.sum(), edges, color=SERIES[0], lw=1.6)
    top = (hist / hist.sum()).max()
    a1.set_ylim(0, top * 1.3)
    for q, lab, ha in ((0.05, "slowest 5 %:\nβ < {:.3f}", "left"), (0.5, "median\nβ = {:.4f}", "right")):
        bq = float(wquantile(ev["beta"], ev["w"], q))
        a1.axvline(1 - bq, color=INK2, lw=0.9, ls="--")
        a1.text((1 - bq) * (1.25 if ha == "left" else 0.8), top * 1.27, lab.format(bq), va="top", ha=ha,
                fontsize=8.5, color=INK2)
    a1.set(xscale="log", xlabel=r"$1-\beta$  (slower →)", ylabel="fraction of coincidences per bin",
           title="Speed of the accepted muons (h = 200 cm)")
    bins = np.arange(-8, 22, 0.25)
    for hh, colr in zip(h, BLUES):
        a2.hist(pseudo[hh], bins, histtype="step", color=colr, lw=1.4, label=f"{hh:.0f} cm")
    a2.set(yscale="log", ylim=(0.5, None), xlabel="measured time, stop − start (ns)",
           ylabel=f"counts per 0.25 ns in {T_RUN/60:.0f} min",
           title="One simulated run at each separation")
    a2.legend(title="separation h", fontsize=8, title_fontsize=8.5, ncol=2, loc="upper right")
    Lm, tm = col(res, "L"), col(res, "tmeas")
    a3.errorbar(Lm, tm, fit["err_mean"], fmt="o", ms=6, color=SERIES[0], mec=SURF, mew=1,
                label=f"MC mean ± error for {T_RUN/60:.0f} min")
    xx = np.linspace(0, 380, 10)
    a3.plot(xx, fit["a"] + fit["b"] * xx, color=INK2, lw=1.1, ls="--",
            label=f"fit: v = ({fit['v_fit']/C:.3f} ± {fit['v_err']/C:.3f}) c")
    a3.set(xlabel=r"mean slant path $\langle L\rangle$ (cm)", ylabel=r"mean measured time (ns)",
           title="Muon speed from the slope", xlim=(0, 380), ylim=(0, 13))
    a3.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_speed.png"))
    plt.close(fig)

    # ---- Fig 3: rate vs separation ----------------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    hf = np.linspace(40, 370, 60)
    iv = vertical_integral("caprice_cos2", P_LO)
    G = np.array([acceptance_cosn(x, 2.0, m=300)[0] for x in hf])
    a1.plot(hf, iv * G, color=INK2, lw=1.1, ls="--", label=r"analytic $I_V\,G_2(h)$, cos² source")
    a1.plot(hf, iv * (W_PAD * L_PAD)**2 / hf**2, color=INK2, lw=0.9, ls=":", label=r"far-field $I_V A^2/h^2$")
    R = col(res, "rate")
    a1.plot(h, R, "o", ms=7, color=SERIES[0], mec=SURF, mew=1, label="Monte Carlo (default source)", zorder=4)
    for x, y in zip(h, R):
        a1.annotate(f"{y:.2f}" if y >= 1 else f"{y:.3f}", (x, y), textcoords="offset points", xytext=(-7, -13),
                    ha="right", fontsize=8, color=INK2)
    a1.set(yscale="log", xlabel="separation h (cm)", ylabel="coincidence rate (s$^{-1}$)",
           title="Coincidence rate falls with solid angle", xlim=(15, 380))
    a1.legend(fontsize=8.5)
    for name in ("caprice_cos2", "guan", "shukla"):
        rr = col(alt[name], "rate")
        a2.plot(h, rr / R, "o-", ms=5, lw=1.4, color=MODEL_COLOR[name], label=SOURCE_MODELS[name][1])
    ob = [k for k in alt if "concrete" in k]
    for k, ls in zip(ob, ("-", "--", ":")):
        a2.plot(h, col(alt[k], "rate") / R, ls=ls, lw=1.4, color=INK2, label=k.split(" + ")[1] + " overhead")
    a2.axhline(1, color=INK, lw=0.8)
    a2.set(xlabel="separation h (cm)", ylabel="rate relative to the default simulation",
           title="How much the answer depends on the inputs", ylim=(0.80, 1.01))
    a2.legend(fontsize=8.5, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_rate.png"))
    plt.close(fig)

    # ---- Fig 4: decay in flight -------------------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    d_dec, d_rng = col(res, "loss_decay") * 1e6, col(res, "loss_range") * 1e6
    a1.plot(h, col(res, "L_over_bg") / (C * TAU0) * 1e6, color=INK2, lw=1.1, ls="--",
            label=r"theory $\langle L/\beta\gamma\rangle / c\tau_0$")
    a1.plot(h, d_dec, "o", ms=7, color=SERIES[0], mec=SURF, mew=1, label="decayed in flight (MC)")
    a1.plot(h, d_rng, "s", ms=6, color=SERIES[1], mec=SURF, mew=1, label="stopped in paddle or air (MC)")
    a1.set(xlabel="separation h (cm)", ylabel="muons lost between the paddles (parts per million)",
           title="Muons lost between the paddles", ylim=(0, None), xlim=(0, 370))
    a1.legend(fontsize=8.5, loc="upper left")
    labels = ["decay signal,\n50 → 350 cm", "muons stopping\nin the extra air", "counting error,\n30 min/position",
              "counting error,\n1 year/position", "separation known\nto 1 mm", "zenith exponent\nknown to 0.1", "source model\n(Guan vs default)"]
    N = fit["N_exp"]
    stat = lambda n50, n350: np.sqrt(1 / n50 + 1 / n350) * 1e6
    Rr = col(res, "rate")
    e_g = np.log(col(alt["guan"], "rate") / alt["guan"][0]["rate"]) - np.log(Rr / Rr[0])
    vals = [d_dec[-1] - d_dec[0], d_rng[-1] - d_rng[0], stat(N[0], N[-1]), stat(Rr[0] * 3.156e7, Rr[-1] * 3.156e7),
            abs(fit["eps_h"][-1] - fit["eps_h"][0]) * 1e6, abs(fit["eps_n"][-1] - fit["eps_n"][0]) * 1e6,
            abs(e_g[-1]) * 1e6]
    y = np.arange(len(vals))[::-1]
    a2.barh(y, vals, height=0.6, color=[SERIES[0]] + [INK2] * 6)
    for yi, v in zip(y, vals):
        a2.text(v * 1.25, yi, f"{v:,.0f} ppm", va="center", fontsize=9, color=INK)
    a2.set_yticks(y, labels, fontsize=8.5)
    a2.set(xscale="log", xlim=(10, max(vals) * 12), xlabel="size of effect on ln[N(350 cm)/N(50 cm)] (ppm)",
           title="The decay signal against everything else")
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_decay.png"))
    plt.close(fig)

if __name__ == "__main__":
    main()
