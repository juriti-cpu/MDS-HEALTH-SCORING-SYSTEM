# Auto-generated pure-Python logistic-regression scorer for system_resources.
# No sklearn / numpy / pickle required.  Python 3.5+ compatible.
#
# Model:  LogisticRegression(C=0.1, class_weight='balanced') + IsotonicRegression calibration
# PR-AUC: 0.8946   Brier: 0.0269   Threshold: 0.480000
# Trained: 2026-03-16T10:09:42.645543+00:00
#
# Usage:
#   from system_resources_logic import score, FEATURES, THRESHOLD
#   prob = score([z1, z2, ...])
#   risk = prob >= THRESHOLD
#   health = 1.0 - prob

import math

THRESHOLD = 0.48

# ---------- 24 z-scored input features (order must match training) ----------
FEATURES = [
    "mds_cpu_total_used_pct_z",
    "mds_cpu_user_pct_z",
    "mds_cpu_kernel_pct_z",
    "mds_cpu_idle_pct_z",
    "mds_load_avg_1m_z",
    "mds_load_avg_5m_z",
    "mds_load_avg_15m_z",
    "mds_processes_total_z",
    "mds_processes_running_z",
    "mds_mem_used_pct_z",
    "mds_mem_total_kb_z",
    "mds_mem_used_kb_z",
    "mds_mem_free_kb_z",
    "mds_mem_buffers_kb_z",
    "mds_mem_cache_kb_z",
    "mds_proc_mem_headroom_min_z",
    "mds_top_proc_cpu_1sec_pct_z",
    "mds_top_proc_mem_used_z",
    "mds_proc_faults_24h_z",
    "cpu_slope_10m_z",
    "cpu_delta_1poll_z",
    "cpu_kernel_delta_1poll_z",
    "mem_free_delta_30m_kb_z",
    "mds_cpu_sustained_high_10m_final_z",
]

# ---------- Logistic regression coefficients (same order as FEATURES) ----------
INTERCEPT = -0.09813775254498056
COEFFICIENTS = [
    0.2411622629454487,    # mds_cpu_total_used_pct_z
    0.2187753943990259,    # mds_cpu_user_pct_z
    0.2118674315567856,    # mds_cpu_kernel_pct_z
    -0.2341586277402272,    # mds_cpu_idle_pct_z
    0.0986735764623106,    # mds_load_avg_1m_z
    0.0582746989296199,    # mds_load_avg_5m_z
    0.0637572984749822,    # mds_load_avg_15m_z
    0.033735008065089,    # mds_processes_total_z
    0.0334121858197427,    # mds_processes_running_z
    0.1326107711878693,    # mds_mem_used_pct_z
    -1.1943576777e-06,    # mds_mem_total_kb_z
    0.013714817696781,    # mds_mem_used_kb_z
    0.0051194487189822,    # mds_mem_free_kb_z
    0.0,    # mds_mem_buffers_kb_z
    0.0,    # mds_mem_cache_kb_z
    1.1505511e-08,    # mds_proc_mem_headroom_min_z
    0.1830859028116232,    # mds_top_proc_cpu_1sec_pct_z
    7.7855659e-09,    # mds_top_proc_mem_used_z
    0.0,    # mds_proc_faults_24h_z
    0.1288639414458325,    # cpu_slope_10m_z
    0.1733577098203245,    # cpu_delta_1poll_z
    0.2796353399388891,    # cpu_kernel_delta_1poll_z
    -0.0225182474066262,    # mem_free_delta_30m_kb_z
    0.051424816861772,    # mds_cpu_sustained_high_10m_final_z
]

# ---------- Isotonic calibration breakpoints ----------
CALIB_X = [0.0053857038879060615, 0.20521097287209164, 0.20603525556917596, 0.4946382031510062, 0.49711572636527557, 0.6596433178630576, 0.683425409047135, 0.7241985344711223, 0.7283838986984589, 0.9182669295376785, 0.9217295151104079, 0.9328173783996827, 0.9375642046742874, 0.9999996240995036, 0.9999998890384135, 0.9999999999715552]
CALIB_Y = [0.0, 0.0, 0.016129032258064516, 0.016129032258064516, 0.02857142857142857, 0.02857142857142857, 0.1111111111111111, 0.1111111111111111, 0.125, 0.125, 0.3333333333333333, 0.3333333333333333, 0.48, 0.48, 1.0, 1.0]

# ---------- Fleet-wide fallback normalization params ----------
# Keys are the RAW feature names (without _z suffix).
NORM_PARAMS = {
    'mds_cpu_total_used_pct': {"mean":                 7.345505, "std":        11.111763},
    'mds_cpu_user_pct': {"mean":                 2.482307, "std":         3.870796},
    'mds_cpu_kernel_pct': {"mean":                 4.863198, "std":         8.203226},
    'mds_cpu_idle_pct': {"mean":                  92.6406, "std":         11.12271},
    'mds_load_avg_1m': {"mean":                 0.386856, "std":         0.432835},
    'mds_load_avg_5m': {"mean":                 0.298512, "std":         0.230284},
    'mds_load_avg_15m': {"mean":                 0.269945, "std":         0.182397},
    'mds_processes_total': {"mean":               352.579366, "std":        68.099824},
    'mds_processes_running': {"mean":                 1.468714, "std":         0.771968},
    'mds_mem_used_pct': {"mean":                50.702606, "std":        12.895562},
    'mds_mem_total_kb': {"mean":           6013771.197093, "std":   1666934.867837},
    'mds_mem_used_kb': {"mean":           2983001.901508, "std":   1004909.601804},
    'mds_mem_free_kb': {"mean":           3001364.429093, "std":   1259443.272512},
    'mds_mem_buffers_kb': {"mean":                      0.0, "std":              1.0},
    'mds_mem_cache_kb': {"mean":                      0.0, "std":              1.0},
    'mds_proc_mem_headroom_min': {"mean":         115759055.798854, "std":  47460988.401269},
    'mds_top_proc_cpu_1sec_pct': {"mean":                 4.167959, "std":         8.517573},
    'mds_top_proc_mem_used': {"mean":        1041989230.259665, "std": 567211497.953297},
    'mds_proc_faults_24h': {"mean":                      0.0, "std":              1.0},
    'cpu_slope_10m': {"mean":                 0.180721, "std":         1.210054},
    'cpu_delta_1poll': {"mean":                 4.003353, "std":        16.357568},
    'cpu_kernel_delta_1poll': {"mean":                 3.361197, "std":        12.114806},
    'mem_free_delta_30m_kb': {"mean":              -664.102085, "std":      7835.203522},
    'mds_cpu_sustained_high_10m_final': {"mean":                 0.488691, "std":         0.723564},
}

# ---------- Raw feature name list (without _z, same order as FEATURES) ----------
RAW_FEATURES = [
    "mds_cpu_total_used_pct",
    "mds_cpu_user_pct",
    "mds_cpu_kernel_pct",
    "mds_cpu_idle_pct",
    "mds_load_avg_1m",
    "mds_load_avg_5m",
    "mds_load_avg_15m",
    "mds_processes_total",
    "mds_processes_running",
    "mds_mem_used_pct",
    "mds_mem_total_kb",
    "mds_mem_used_kb",
    "mds_mem_free_kb",
    "mds_mem_buffers_kb",
    "mds_mem_cache_kb",
    "mds_proc_mem_headroom_min",
    "mds_top_proc_cpu_1sec_pct",
    "mds_top_proc_mem_used",
    "mds_proc_faults_24h",
    "cpu_slope_10m",
    "cpu_delta_1poll",
    "cpu_kernel_delta_1poll",
    "mem_free_delta_30m_kb",
    "mds_cpu_sustained_high_10m_final",
]

# ========================== scoring functions ==========================

def _sigmoid(x):
    """Numerically-stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _calibrate_prob(prob):
    """Piecewise-linear interpolation on isotonic calibration curve."""
    try:
        v = float(prob)
    except Exception:
        return 0.0
    if not CALIB_X or not CALIB_Y:
        return max(0.0, min(1.0, v))
    if len(CALIB_X) != len(CALIB_Y):
        return max(0.0, min(1.0, v))
    x = max(0.0, min(1.0, v))
    if x <= CALIB_X[0]:
        return float(CALIB_Y[0])
    if x >= CALIB_X[-1]:
        return float(CALIB_Y[-1])
    idx = 1
    while idx < len(CALIB_X) and x > CALIB_X[idx]:
        idx += 1
    x0 = float(CALIB_X[idx - 1])
    x1 = float(CALIB_X[idx])
    y0 = float(CALIB_Y[idx - 1])
    y1 = float(CALIB_Y[idx])
    if x1 <= x0:
        return y1
    ratio = (x - x0) / (x1 - x0)
    return y0 + ratio * (y1 - y0)


def score_raw(z_features):
    """Compute raw sigmoid probability from z-scored features."""
    logit = INTERCEPT
    for i in range(len(COEFFICIENTS)):
        try:
            logit += COEFFICIENTS[i] * float(z_features[i])
        except (IndexError, TypeError, ValueError):
            pass
    return _sigmoid(logit)


def score(z_features):
    """Full scoring pipeline: logistic regression -> sigmoid -> isotonic calibration."""
    raw_prob = score_raw(z_features)
    return _calibrate_prob(raw_prob)


def z_score_features(raw_dict):
    """Convenience: z-score a dict of raw feature values using NORM_PARAMS."""
    z_vals = []
    for raw_name in RAW_FEATURES:
        val = 0.0
        try:
            val = float(raw_dict.get(raw_name, 0.0))
        except (TypeError, ValueError):
            val = 0.0
        params = NORM_PARAMS.get(raw_name)
        if params:
            mean = float(params.get("mean", 0.0))
            std = float(params.get("std", 1.0))
            if std < 1e-9:
                std = 1e-9
            z_vals.append((val - mean) / std)
        else:
            z_vals.append(val)
    return z_vals


def score_from_raw(raw_dict):
    """End-to-end: raw feature dict -> z-score -> LR -> isotonic -> P(abnormal)."""
    return score(z_score_features(raw_dict))
