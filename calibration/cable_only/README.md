# Cable-only calibration

Uses only the cable-in calibrator runs (`../200ns_delay_cable/cabletest_*.csv`). Runs without the cable are ignored.
Assumes the cable is exactly 200 ns, so calibrator peak k of period P is at 200 + kP ns.
Fit: straight line through the 10 lowest peaks (210-260 ns), where Run 1 and Run 2 sit.

Run: `python3 plot_cable_only.py`

| Output | What it shows |
|---|---|
| `plots/1_cable_spectra_time.png` | the 10, 20, 40 ns cable runs on the time axis, each peak labelled |
| `plots/2_calibration_fit.png` | peak voltage against set time, fit, residuals, Run 1 / Run 2 marked |
| `plots/3_runs_vs_calibration_peaks.png` | zoom: Run 1 and Run 2 peaks next to the calibration peaks |
| `plots/4_run_spectra_time.png` | full Run 1 and Run 2 spectra on the time axis |
| `cable_only_peaks.csv` | every calibration peak: period, k, set time, voltage, error, fitted time, residual |
| `cable_only_results.txt` | calibration constants and run peak positions |
