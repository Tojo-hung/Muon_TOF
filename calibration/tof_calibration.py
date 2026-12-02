"""Time calibration for the Muon TOF analysis scripts. All constants come from calibration_constants.json,
written by calibration/200ns_delay_cable/calibrate_delay_cable.py (see report/calibration_report.pdf).

    t_minus_cable(V)  interval with the delay cable removed, for data taken WITH the cable (cable-in calibration)
    t_no_cable(V)     interval for anything taken WITHOUT the cable (no-cable calibration)
    *_err(V, sV)      error on the above, from the calibration covariance and the voltage error sV
    D_NS, BIN_NS      measured cable delay; ns per 0.02 V bin with the cable-in calibration

Use from a script two folders below the repo root:
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "calibration"))
    from tof_calibration import t_minus_cable, BIN_NS
"""
from pathlib import Path
import json
import numpy as np

_c = json.loads((Path(__file__).resolve().parent / "calibration_constants.json").read_text())
_nc, _ci, _d = _c["no_cable"], _c["cable_in"], _c["delay_cable"]

A_NO_CABLE, B_NO_CABLE = _nc["a_V_per_ns"], _nc["b_V"]
A_CABLE, B_CABLE = _ci["a_V_per_ns"], _ci["b_V"]
D_NS, D_STAT_NS, D_SYST_NS = _d["D_ns"], _d["stat_ns"], _d["syst_ns"]
BIN_V = _c["bin_width_V"]
BIN_NS = BIN_V / A_CABLE
BIN_NS_NO_CABLE = BIN_V / A_NO_CABLE
CABLE_METHOD_SYST_NS = _ci["method_syst_ns"]


def _err(V, sV, a, b, cov):
    V = np.asarray(V, float)
    ga, gb = -(V - b) / a ** 2, -1 / a
    return np.sqrt(ga ** 2 * cov[0][0] + gb ** 2 * cov[1][1] + 2 * ga * gb * cov[0][1] + (np.asarray(sV) / a) ** 2)


def t_minus_cable(V):
    return (np.asarray(V, float) - B_CABLE) / A_CABLE


def t_minus_cable_err(V, sV=0.0):
    """Statistical error only; add CABLE_METHOD_SYST_NS in quadrature for absolute times."""
    return _err(V, sV, A_CABLE, B_CABLE, _ci["cov_ab"])


def t_no_cable(V):
    return (np.asarray(V, float) - B_NO_CABLE) / A_NO_CABLE


def t_no_cable_err(V, sV=0.0):
    return _err(V, sV, A_NO_CABLE, B_NO_CABLE, _nc["cov_ab"])


def ns_per_V():
    """Scale for widths and differences (cable-in calibration)."""
    return 1 / A_CABLE
