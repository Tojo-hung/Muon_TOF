# Muon TOF Monte Carlo, version 2: model, math, results, sources

Script: `muon_tof_sim.py` (`python3 muon_tof_sim.py`, about 80 s, needs only numpy and matplotlib).
Output: `figures/v2/fig1_source.png` … `fig4_decay.png` and every printed number in `figures/v2/sim_output.txt`.
It replaces `muon_tof_mc.py` and `muon_tof_simple.py`, which are left in place for comparison.

All numbers below are for the default configuration: paddles 38.5 × 80 × 1 cm, open sky, 30 min per position.

## 1. Headline results

| h (cm) | ⟨θ⟩ (deg) | ⟨L⟩ (cm) | rate (s⁻¹) | counts in 30 min | ⟨TOF⟩ (ns) | TOF spread, measured (ns) | decayed in flight (ppm) | stopped between paddles (ppm) |
|---|---|---|---|---|---|---|---|---|
| 50  | 22.0 | 55.40  | 14.77 | 26 582 | 1.873  | 1.43 | 81  | 563 |
| 100 | 14.9 | 104.65 | 6.131 | 11 036 | 3.543  | 1.88 | 161 | 672 |
| 150 | 11.0 | 153.68 | 3.173 | 5 711  | 5.205  | 2.05 | 241 | 732 |
| 200 | 8.6  | 202.96 | 1.900 | 3 421  | 6.875  | 2.14 | 322 | 782 |
| 250 | 7.0  | 252.45 | 1.255 | 2 259  | 8.553  | 2.20 | 402 | 835 |
| 300 | 5.9  | 302.09 | 0.887 | 1 596  | 10.235 | 2.25 | 482 | 868 |
| 350 | 5.1  | 351.81 | 0.659 | 1 186  | 11.920 | 2.29 | 562 | 908 |

* **Speed.** The muons that make a coincidence have median β = 0.9986 (median p = 2.0 GeV/c, mean 4.4 GeV/c).
  The slowest 5 % have β < 0.940 and the slowest 1 % have β < 0.79. A straight-line fit of ⟨TOF⟩ against ⟨L⟩
  gives **v = (0.984 ± 0.003) c** for 30 min per position. The spectrum predicts c/⟨1/β⟩ = 0.986 c.
* **Rate.** 14.8 s⁻¹ at 50 cm falling to 0.66 s⁻¹ at 350 cm. Each paddle alone sees about 42 muons per second.
  Accidental coincidences in a 50 ns window are about 2 × 10⁻⁴ s⁻¹ and can be ignored.
* **Lifetime from the change of flux.** Decay in flight removes 81 ppm of the coincidences at 50 cm and 562 ppm at
  350 cm. That 481 ppm change is the whole signal. It is smaller than the effect of a 1 mm error in the separation
  (1471 ppm), and about the same size as the muons that stop in the extra air (345 ppm). The apparatus cannot
  measure the lifetime this way (section 6). What it does give is the lab-frame prediction: ⟨γ⟩τ₀ = 91 µs
  (median 41 µs) and a mean decay length of 6.6 km.

## 2. What was rethought

| Old simulations | Problem | Version 2 |
|---|---|---|
| Paddles 20 × 50 cm | `Sketch&Tables.ipynb` now says 38.5 × 80 cm, so the old rates are 7 to 10 times too low | Reads 38.5 × 80 cm. Reproduces the notebook's G to 4 digits |
| cos²θ for every momentum | Slow muons are more vertical, fast ones flatter (PDG) | Joint I(p, θ) from Reyna's scaling. Three other published models run for comparison |
| Rate normalised to Rossi's I_V, spectrum used for shape only | Two inputs that need not agree | Absolute rate comes from the same spectrum that sets the speeds. Checked against PDG and Rossi |
| Momentum cut at 0.2 GeV/c | The slowest muons set the TOF tail, the decays and the stopping losses | Sampled down to 0.02 GeV/c with a stated extrapolation. Building overburden is a parameter |
| Sample directions, keep the 0.3 to 12 % that hit B | Wasteful, noisy at 350 cm | A point on each paddle, solid angle in the weight. Every muon counts |
| Bethe formula without density effect, stepped | Step error, and the loss is overestimated at GeV energies | Density effect included, range tables, agrees with PDG tables to 0.2 % below 1 GeV |
| Light speed in paddle c/1.58 | An upper bound. Measured values are 12.6 to 16 cm/ns | 15 cm/ns, adjustable |
| "28 years" from counting statistics only | Systematics are larger than statistics | Decay signal compared with geometry, source and stopping systematics |

## 3. The model and its math

Units: cm, ns, MeV. θ is the zenith angle, c = cos θ where it is not the speed of light.

### 3.1 Source: I(p, θ)

The differential intensity I(p, θ) is the number of muons per cm² (normal to the direction), per second, per
steradian, per GeV/c.

**Vertical spectrum (data).** I_V(p) is the CAPRICE94 μ⁺ + μ⁻ table of Kremer et al. (22 points, 0.2 to 120 GeV/c),
joined by straight lines in log-log.

**Zenith dependence (Reyna 2006).** With the scaling variable ζ = p cos θ,

```
I(p, θ) = cos³θ · I_V(p cos θ)
```

Locally I ∝ cosⁿθ with

```
n(p) = d ln I / d ln cos θ = 3 + d ln I_V / d ln p
```

so n ≈ 3.5 at 0.3 GeV/c where the spectrum still rises, n ≈ 2.4 at 1 GeV/c, n ≈ 1.7 at 3 GeV/c and n → 0 at 100 GeV/c
(Fig. 1, right). Integrated over momentum, an integration by parts gives ∫ n(p) I_V dp / ∫ I_V dp = 2, so the
total intensity still follows cos²θ. The simulation confirms this: n_eff = 2.00.

**Below the data (assumption).** Under 0.25 GeV/c the differential range spectrum is taken as flat: the number
of muons stopping per g/cm² stays at its 0.25 GeV/c value, I_V (dp/dR) = 5.0 × 10⁻⁶ g⁻¹ s⁻¹ sr⁻¹. Then
I_V(p) = I_V(0.25) · (dR/dp)(p) / (dR/dp)(0.25), with dR/dp = β/S(p). These muons are 2.1 to 2.5 % of the
coincidences. Above 120 GeV/c the last two points are extended as a power law (0.05 % of the flux).

**Checks against published integrals** (m⁻² s⁻¹ sr⁻¹):

| Model | I_V(p > 1 GeV/c) | I_V(p > 0.35) | I_V(all) | horizontal flux (m⁻² s⁻¹) | n_eff |
|---|---|---|---|---|---|
| CAPRICE94 × Reyna scaling (default) | 62.6 | 81.7 | 87.9 | 138 | 2.00 |
| Guan 2015 | 60.4 | 78.5 | 88.3 | 134 | 2.14 |
| Shukla 2018 | 57.5 | 74.9 | 87.0 | 137 | 1.99 |
| Reyna 2006 fit | 70.2 | 85.8 | 88.0 | 138 | 2.00 |
| Published | ≈ 70 (PDG) | 83 (Rossi, hard component) | | ≈ 167 (PDG, "1 per cm² per min") | ≈ 2 (PDG) |

CAPRICE94 sits 10 % under the PDG round number above 1 GeV/c and agrees with Rossi's hard component to 2 %.
Treat the absolute rate as good to about 10 %.

### 3.2 Geometry and event weight

A muon crossing point r_A on paddle A and r_B on paddle B has r² = h² + (x_B − x_A)² + (y_B − y_A)² and
cos θ = h/r. The flux through dA_A is I cos θ dΩ, and dΩ = dA_B cos θ / r². So

```
R(h) = ∫dp ∫dA_A ∫dA_B  I(p, θ) cos²θ / r²
```

The Monte Carlo draws p from the vertical spectrum, density g(p) = I_V(p)/∫I_V dp, and the two points uniformly.
Each muon carries the weight

```
w = I(p, θ) cos²θ / r² · (A_A A_B) / (N g(p))        [s⁻¹]
```

and R = Σw. Every average in section 1 is weighted by w.

**Analytic check.** For I = I_V cosⁿθ and two identical aligned rectangles W × L, the 4-D integral reduces to

```
G_n(h) = ∫_{−W}^{W} ∫_{−L}^{L} (W − |Δx|)(L − |Δy|) · h^{n+2} / (h² + Δx² + Δy²)^{(n+4)/2} dΔx dΔy
```

and R = I_V G_n. In the far field G_n → A²/h². The Monte Carlo with a cos² source agrees with I_V G₂ to
0.07 % or better at every height, and G₂ matches the notebook table (1681.2, 698.1, …, 75.05 cm² sr).

### 3.3 Energy loss

Mean stopping power (PDG, Bethe equation with Sternheimer's density correction δ):

```
S = −dE/dx = K (Z/A) (1/β²) [ ½ ln(2 m_e c² β²γ² T_max / I²) − β² − δ/2 ]
T_max = 2 m_e c² β²γ² / (1 + 2γ m_e/m_μ + (m_e/m_μ)²)
```

Three functions of kinetic energy T are tabulated per material:

```
R(T) = ∫₀ᵀ dT'/S          range (g/cm²)
Θ(T) = ∫₀ᵀ dT'/(S β c)    lab time to stop
Π(T) = ∫₀ᵀ dT'/(S βγ c)   proper time to stop
```

A slab of mass thickness x changes T_in to T_out = R⁻¹(R(T_in) − x). The muon spends lab time
[Θ(T_in) − Θ(T_out)]/ρ and proper time [Π(T_in) − Π(T_out)]/ρ in it. There is no step size.
The path is: overburden → top half of A → **start** → bottom half of A → air (h − t)/cos θ → top half of B → **stop**.

Check against the PDG muon tables: dE/dx agrees within 0.2 % from 10 MeV to 1 GeV and within 1 % at 10 GeV.
Ranges agree within 0.4 % above 20 MeV. A coincident muon loses 2.6 to 3.2 MeV between the mid-planes.

### 3.4 Time of flight and speed

```
TOF = t_lab(mid-plane A → mid-plane B) = ∫ dl / (β c)
t_measured = TOF + (d_B − d_A)/v_eff + jitter
```

d is the distance from the hit to the PMT end of the paddle. With both PMTs on the same end, ⟨d_B − d_A⟩ = 0,
so the mean is unbiased and only the width grows. That width is the dominant one: at large h the two hit
positions are independent, and σ = L·√(2/12)/v_eff = 2.2 ns for an 80 cm paddle. The speed spread contributes
0.2 to 0.7 ns and the assumed jitter 0.35 ns.

Since TOF_i = L_i/(β_i c), the slope of ⟨TOF⟩ against ⟨L⟩ is ⟨1/β⟩/c and the fit returns the harmonic mean speed.

* Fitting against h instead of ⟨L⟩ gives v = 0.9986 c, which is 1.45 % too high. Use ⟨L⟩ from column 3.
* The MIT two-position formula v = D/(T_d − T_u) with 50 and 350 cm gives (0.984 ± 0.007) c in 30 min each.
* The source model matters more than the statistics: the predicted v runs from 0.967 c (Shukla) to 0.994 c
  (Reyna fit), because the models disagree below 0.5 GeV/c where there is little data (Fig. 1, left). The
  default follows the CAPRICE94 points, so 0.984 c is the best estimate, with about ± 0.01 c from the
  low-momentum spectrum.

### 3.5 Decay in flight

In its own frame the muon lives τ₀ = 2.1969811 µs. Proper time advances as dτ = dl/(βγc), so the survival
probability between the paddles is

```
P = exp(−τ/τ₀),   τ = ∫ dl/(βγ c) ≈ L/(βγ c)   →   P ≈ 1 − L/(βγ c τ₀),   βγ = p/(m_μ c)
```

and the fraction of coincidences lost to decay is

```
δ(h) = ⟨L/(βγ)⟩ / (c τ₀),        c τ₀ = 658.6 m
```

With ⟨1/βγ⟩ = 0.10 this is 1.6 ppm per cm of path. The Monte Carlo value and this formula agree to 0.8 %.
Inverting the formula returns τ = 2.18 µs from an input of 2.197 µs. The 0.7 % difference is the slowing down
of the muons between the paddles, which the formula ignores.

In the lab frame the mean life is γτ₀. For the accepted muons ⟨γ⟩ = 42, so ⟨γ⟩τ₀ = 91 µs, and the median muon
(γ = 18.6) lives 41 µs.

## 4. Speed (Fig. 2)

| h (cm) | ⟨p⟩ (GeV/c) | median p | ⟨β⟩ | β, slowest 1 % | slowest 5 % | slowest 25 % | median | ⟨γ⟩ |
|---|---|---|---|---|---|---|---|---|
| 50  | 4.79 | 2.13 | 0.9887 | 0.809 | 0.9475 | 0.9940 | 0.9988 | 45.3 |
| 200 | 4.39 | 1.96 | 0.9873 | 0.790 | 0.9400 | 0.9930 | 0.9986 | 41.6 |
| 350 | 4.35 | 1.95 | 0.9872 | 0.789 | 0.9392 | 0.9929 | 0.9985 | 41.2 |

The mean momentum drops by 9 % from 50 to 350 cm. At 50 cm the paddles accept angles out to 60°, and inclined
muons are harder. The old cos² model has no such effect.

## 5. Rate (Fig. 3)

The fall with h is solid angle. Building material overhead lowers the rate by about the same factor at every
height: 2 to 3 % for 46 g/cm² of concrete (a 20 cm slab), 5 % for 100 g/cm², 11 % for 200 g/cm². The source
models agree within 3 %. Not included: the soft component (electrons), paddle inefficiency (set to 1), and
dead time.

## 6. Can the lifetime come from the change of flux with separation? (Fig. 4)

The counts are N(h) = T · R_geom(h) · [1 − δ_decay(h) − δ_stop(h)]. To get τ you divide N by the computed
acceptance and fit the slope of what is left.

**Statistics.** Fitting the amplitude s of the known decay shape (s = 1 for the true lifetime) with a free
normalisation gives var(s) = 1 / [T Σ R_i (δ_i − δ̄)²]. A 3σ detection needs 2.1 × 10⁷ s per position,
**about 5 years in total**. A 10 % lifetime needs about 50 years.

**Systematics** (shift in ln[N(350)/N(50)], and the resulting bias on s):

| Effect | Shift (ppm) | Bias on s |
|---|---|---|
| Decay signal itself | 481 | (s = 1) |
| Muons stopping in the extra air, if ignored | 345 | −0.8 |
| Paddle width wrong by 1 mm | 827 | −2.4 |
| Every separation wrong by 1 mm | 1 471 | −3.8 |
| Zenith exponent 2.1 instead of 2.0 | 9 238 | −26 |
| Guan source model instead of the default | 11 933 | −34 |

A bias of −3.8 means the fitted decay rate would come out at −2.8 times the true one. For a 10 % lifetime the
separations would have to be known to about 0.03 mm and the zenith exponent to about 0.0005. Day-to-day changes
of the muon rate with air pressure are also far larger than 481 ppm (general knowledge, not checked against
a source here).

**Scale.** A 1 % decay loss needs 66 m of path, and 10 % needs 660 m. This is why the MIT guide uses the
measured speed together with the known variation of the flux with altitude, and why Rossi and Hall worked
with an altitude difference of kilometres.

**What this apparatus can support.** The measured v gives the transit time from the production altitude:
15 km / v ≈ 50 µs ≈ 23 τ₀. Without time dilation the surviving fraction would be e⁻²³ ≈ 10⁻¹⁰. The rest
lifetime itself comes from stopped muons (section 3 of `MC_NOTES.md` and Fig. 4 of the old script still apply).

## 7. Assumptions to confirm

| Quantity | Value | Status |
|---|---|---|
| Paddle footprint | 38.5 × 80 cm | from the notebook. Its comment still says "ASSUMED 30 × 30" |
| Paddle thickness | 1.0 cm | **assumed** |
| Overburden | 0 g/cm² | **unknown**. Set `OVERBURDEN` for your room |
| Paddles centred above each other, PMTs on the same end | yes | from the sketch |
| Light speed along the paddle | 15 cm/ns | literature range 12.6 to 16. Measure it |
| Timing jitter per channel | 0.25 ns | **assumed** |
| Paddle efficiency | 1.0 | **assumed** |
| Spectrum below 0.2 GeV/c | flat range spectrum | **assumption**, no data in the repo |
| Reyna scaling below 1 GeV/c | used | extrapolated. Reyna fitted p > 1 GeV/c |
| Site | CAPRICE94 was at Lynn Lake, 360 m, in July 1994 | Kingston differs slightly in altitude and geomagnetic cutoff |
| Energy-loss fluctuations, multiple scattering | ignored | scattering is a few mrad for the slowest muons |
| Coincidence condition | muon reaches the mid-plane of B | depends on your discriminator threshold |

## 8. Sources

Read for this version:

* **Vertical spectrum and charge ratio.** J. Kremer et al., Phys. Rev. Lett. 83, 4241 (1999), Table I, CAPRICE94 columns
  (`Energy_Spectrum_Cosmic_Muons.pdf`, this repo).
* **Zenith scaling.** D. Reyna, "A Simple Parameterization of the Cosmic-Ray Muon Momentum Spectra at the Surface as a
  Function of Zenith Angle", arXiv:hep-ph/0604145 (2006), eqs. 1 to 3. https://arxiv.org/abs/hep-ph/0604145
* **Comparison model.** M. Guan et al., "A parametrization of the cosmic-ray muon flux at sea-level", arXiv:1509.06176 (2015),
  eqs. 2 and 3. https://arxiv.org/abs/1509.06176
* **Comparison model.** P. Shukla and S. Sankrith, "Energy and angular distributions of atmospheric muons at the Earth",
  arXiv:1606.06907 (2018), eq. 10 and Table 1 (Tsukuba row). https://arxiv.org/abs/1606.06907
* **Integral intensity, cos²θ and its momentum dependence, mean energy.** Particle Data Group, *Review of Particle Physics*,
  "Cosmic rays", section on muons at the surface. Text read in the 2000 edition:
  https://ccwww.kek.jp/pdg/2000/cosmicrayrppbook.pdf
* **Stopping-power parameters and validation tables.** PDG Atomic and Nuclear Properties, muon tables
  (D. E. Groom, N. V. Mokhov, S. I. Striganov, At. Data Nucl. Data Tables 78, 183 (2001)):
  https://pdg.lbl.gov/2024/AtomicNuclearProperties/MUE/muE_polyvinyltoluene.txt ,
  https://pdg.lbl.gov/2024/AtomicNuclearProperties/MUE/muE_air_dry_1_atm.txt ,
  https://pdg.lbl.gov/2024/AtomicNuclearProperties/MUE/muE_shielding_concrete.txt
* **Speed method (eqs. 9 to 11), I_V = 0.83 × 10⁻² cm⁻² s⁻¹ sr⁻¹ (quoting Rossi 1948), lifetime-in-motion argument.**
  MIT Department of Physics, "The Speed and Decay of Cosmic-Ray Muons" (`MIT_3rd_Muon.pdf`, this repo).
* **Effective light speed in scintillator bars.** arXiv:1709.08972 (15.5 cm/ns), arXiv:2109.03078 (14.5 to 15.9 cm/ns),
  arXiv:1407.7395 (12.6 cm/ns).
* **EJ-200 density.** `Eljen_EJ-200_Plastic_Scintillator_Datasheet.pdf` (this repo), as in `MC_NOTES.md`.

Standard references, cited from memory and not re-read here:

* Muon mass and mean life: Particle Data Group, S. Navas et al., Phys. Rev. D 110, 030001 (2024).
* Bethe equation: PDG review "Passage of particles through matter".
* Geometric factor of counter telescopes: J. D. Sullivan, Nucl. Instrum. Methods 95, 5 (1971).
* B. Rossi, Rev. Mod. Phys. 20, 537 (1948). B. Rossi and D. B. Hall, Phys. Rev. 59, 223 (1941).
