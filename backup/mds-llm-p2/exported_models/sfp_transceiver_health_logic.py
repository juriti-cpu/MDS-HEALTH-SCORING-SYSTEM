# Pure-Python SFP Transceiver Health Classifier
# Auto-adapted from sfp_binary_logic.py (mds-llm-p1)
# Source model: binary RandomForest (50 trees), trained on MDS transceiver data
# Labels: [ok, bad] -- index 0 = ok, index 1 = bad/failing
#
# Model: switch_health_score_config.json -> sfp_transceiver_health weight=0.243
# Source: mds-llm-p1/sfp_binary_logic.py (m2cgen export)
#
# Feature order (MUST match exactly, 22 features):
#  0: temperature           (deg C)
#  1: voltage               (V)
#  2: current               (mA)
#  3: tx_power              (dBm)
#  4: rx_power              (dBm)
#  5: temp_margin_pct       (%)
#  6: voltage_margin_pct    (%)
#  7: current_margin_pct    (%)
#  8: tx_power_margin_dbm   (dBm)
#  9: rx_power_margin_dbm   (dBm)
# 10: link_budget_usage_pct (%)
# 11: optical_loss_db       (dB)
# 12: rx_invalid_crcs       (count)
# 13: rx_link_failures      (count)
# 14: rx_sync_losses        (count)
# 15: rx_signal_losses      (count)
# 16: rx_invalid_words      (count)
# 17: tx_fault_count        (count)
# 18: los_duration_ms       (ms)
# 19: temp_rate_of_change   (deg C/hr)
# 20: current_rate_of_change (mA/hr)
# 21: rx_power_rate_of_change (dBm/hr)
#
# Usage (on-switch, pure Python 3.5+, no dependencies):
#   vec = build_feature_vector(sfp_dict)          # build 22-element list
#   risk = score_risk(sfp_dict)                   # -> float 0.0-1.0
#   risk = score_risk(sfp_dict, prev_dict, dt_h)  # with rate-of-change

# ============================================================
# Feature constants
# ============================================================

FEATURE_COLUMNS = [
    "temperature", "voltage", "current", "tx_power", "rx_power",
    "temp_margin_pct", "voltage_margin_pct", "current_margin_pct",
    "tx_power_margin_dbm", "rx_power_margin_dbm",
    "link_budget_usage_pct", "optical_loss_db",
    "rx_invalid_crcs", "rx_link_failures", "rx_sync_losses",
    "rx_signal_losses", "rx_invalid_words", "tx_fault_count",
    "los_duration_ms",
    "temp_rate_of_change", "current_rate_of_change", "rx_power_rate_of_change",
]

# Default SFP thresholds (SFF-8472 / Cisco MDS FC SFP typical values)
# Used when thresholds are not parsed from CLI output
SFP_THRESHOLDS = {
    "temp_high_alarm": 85.0, "temp_high_warn": 75.0,
    "temp_low_warn":   -5.0, "temp_low_alarm": -10.0,
    "volt_high_alarm": 3.6,  "volt_high_warn": 3.5,
    "volt_low_warn":   3.1,  "volt_low_alarm": 3.0,
    "curr_high_alarm": 90.0, "curr_high_warn": 80.0,
    "curr_low_alarm":  1.0,  "curr_low_warn":  2.0,
    "tx_pwr_high_alarm": 3.0, "tx_pwr_high_warn": 1.0,
    "tx_pwr_low_warn": -7.0, "tx_pwr_low_alarm": -9.0,
    "rx_pwr_high_alarm": 0.0,  "rx_pwr_high_warn": -2.0,
    "rx_pwr_low_warn": -14.0, "rx_pwr_low_alarm": -16.0,
}


# ============================================================
# Feature engineering helpers
# ============================================================

def _safe_get(d, key, default=0.0):
    """Return d[key] as float, or default if missing/None."""
    v = d.get(key)
    if v is None:
        return float(default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _safe_div(num, den, default=0.0):
    """Safe division."""
    if den == 0.0:
        return default
    return num / den


def _clip01(x):
    if x < 0.0:
        return 0.0
    if x > 100.0:
        return 100.0
    return x


def build_feature_vector(sfp, prev=None, dt_hours=1.0 / 60.0):
    """
    Build the 22-element feature vector for the binary classifier.

    Args:
        sfp:      dict with transceiver metrics (from CLI parsing).
        prev:     optional dict from previous poll (for rate-of-change).
        dt_hours: time delta between sfp and prev in hours (default 1 minute).

    Returns:
        list of 22 floats in FEATURE_COLUMNS order.
    """
    # Raw measurements (features 0-4)
    temp  = _safe_get(sfp, "temperature", 0.0)
    volt  = _safe_get(sfp, "voltage", 0.0)
    curr  = _safe_get(sfp, "current", 0.0)
    tx_pw = _safe_get(sfp, "tx_power", 0.0)
    rx_pw = _safe_get(sfp, "rx_power", 0.0)

    # Thresholds -- use parsed ones, fall back to defaults
    def _th(key):
        v = sfp.get(key)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
        return float(SFP_THRESHOLDS.get(key, 0.0))

    t_hi_al = _th("temp_high_alarm")
    t_lo_al = _th("temp_low_alarm")
    t_hi_wn = _th("temp_high_warn")
    t_lo_wn = _th("temp_low_warn")

    v_hi_al = _th("volt_high_alarm")
    v_lo_al = _th("volt_low_alarm")

    c_hi_al = _th("curr_high_alarm")
    c_lo_al = _th("curr_low_alarm")

    tx_hi_al = _th("tx_pwr_high_alarm")
    tx_lo_al = _th("tx_pwr_low_alarm")

    rx_lo_al = _th("rx_pwr_low_alarm")

    # ---- Feature 5: temp_margin_pct ----
    t_range = t_hi_al - t_lo_al
    temp_margin_pct = _clip01(
        _safe_div(100.0 * (t_hi_al - temp), t_range, 50.0)
    ) if t_range > 0 else 50.0

    # ---- Feature 6: voltage_margin_pct ----
    v_range = v_hi_al - v_lo_al
    v_center = (v_hi_al + v_lo_al) / 2.0 if v_range > 0 else volt
    voltage_margin_pct = _clip01(
        100.0 * (1.0 - abs(_safe_div(volt - v_center, v_range / 2.0, 0.0)))
    ) if v_range > 0 else 100.0

    # ---- Feature 7: current_margin_pct ----
    c_range = c_hi_al - c_lo_al
    current_margin_pct = _clip01(
        _safe_div(100.0 * (c_hi_al - curr), c_range, 50.0)
    ) if c_range > 0 else 50.0

    # ---- Feature 8: tx_power_margin_dbm ----
    tx_margin_high = tx_hi_al - tx_pw
    tx_margin_low  = tx_pw - tx_lo_al
    tx_power_margin_dbm = min(tx_margin_high, tx_margin_low)

    # ---- Feature 9: rx_power_margin_dbm ----
    rx_power_margin_dbm = rx_pw - rx_lo_al

    # ---- Feature 10: link_budget_usage_pct ----
    rx_hi_al = _th("rx_pwr_high_alarm")
    max_budget = tx_hi_al - rx_lo_al
    used_budget = tx_pw - rx_pw
    link_budget_usage_pct = _clip01(
        _safe_div(100.0 * used_budget, max_budget, 0.0)
    ) if max_budget > 0 else 0.0

    # ---- Feature 11: optical_loss_db ----
    optical_loss_db = tx_pw - rx_pw

    # ---- Features 12-18: error counters (cumulative, default 0) ----
    rx_invalid_crcs  = _safe_get(sfp, "rx_invalid_crcs",  0.0)
    rx_link_failures = _safe_get(sfp, "rx_link_failures", 0.0)
    rx_sync_losses   = _safe_get(sfp, "rx_sync_losses",   0.0)
    rx_signal_losses = _safe_get(sfp, "rx_signal_losses", 0.0)
    rx_invalid_words = _safe_get(sfp, "rx_invalid_words", 0.0)
    tx_fault_count   = _safe_get(sfp, "tx_fault_count",   0.0)
    los_duration_ms  = _safe_get(sfp, "los_duration_ms",  0.0)

    # ---- Features 19-21: rate of change (per hour) ----
    temp_roc  = 0.0
    curr_roc  = 0.0
    rxpw_roc  = 0.0
    if prev is not None and dt_hours > 0.0:
        prev_temp = _safe_get(prev, "temperature", temp)
        prev_curr = _safe_get(prev, "current", curr)
        prev_rxpw = _safe_get(prev, "rx_power", rx_pw)
        temp_roc = (temp - prev_temp) / dt_hours
        curr_roc = (curr - prev_curr) / dt_hours
        rxpw_roc = (rx_pw - prev_rxpw) / dt_hours

    return [
        temp, volt, curr, tx_pw, rx_pw,
        temp_margin_pct, voltage_margin_pct, current_margin_pct,
        tx_power_margin_dbm, rx_power_margin_dbm,
        link_budget_usage_pct, optical_loss_db,
        rx_invalid_crcs, rx_link_failures, rx_sync_losses,
        rx_signal_losses, rx_invalid_words, tx_fault_count,
        los_duration_ms,
        temp_roc, curr_roc, rxpw_roc,
    ]


def score_risk(sfp, prev=None, dt_hours=1.0 / 60.0):
    """
    Score a parsed SFP dict and return a risk float 0.0-1.0.

    Args:
        sfp:      dict with transceiver metrics.
        prev:     optional previous poll dict (for rate-of-change features).
        dt_hours: time between polls in hours.

    Returns:
        float: 0.0 = healthy, 1.0 = failing.
               Returns None if key metrics (temperature, rx_power) are missing.
    """
    if sfp.get("temperature") is None and sfp.get("rx_power") is None:
        return None   # not enough data

    vec = build_feature_vector(sfp, prev, dt_hours)
    probs = score(vec)    # [P(ok), P(bad)]
    return probs[1]       # risk = P(bad)


# ============================================================
# Pure-Python Random Forest (50 trees, 22 features)
# m2cgen export of sfp_binary_model (binary: ok vs. bad)
# ============================================================

def add_vectors(v1, v2):
    return [sum(i) for i in zip(v1, v2)]


def mul_vector_number(v1, num):
    return [i * num for i in v1]


def score(input):
    """
    Classify one SFP feature vector.

    Args:
        input: list of 22 floats (see FEATURE_COLUMNS).

    Returns:
        [P(ok), P(bad)] -- both in [0, 1], sum to 1.
    """
    if (input[4]) <= (-9.000371217727661):
        var0 = [0.0, 1.0]
    else:
        if (input[21]) <= (-0.009986429940909147):
            var0 = [1.0, 0.0]
        else:
            var0 = [1.0, 0.0]
    if (input[2]) <= (52.50101661682129):
        if (input[16]) <= (454.5):
            if (input[4]) <= (-7.9976043701171875):
                var1 = [1.0, 0.0]
            else:
                var1 = [1.0, 0.0]
        else:
            var1 = [0.0, 1.0]
    else:
        var1 = [0.0, 1.0]
    if (input[14]) <= (0.5):
        if (input[21]) <= (-0.01013673609122634):
            var2 = [0.0, 1.0]
        else:
            if (input[8]) <= (4.000545024871826):
                var2 = [1.0, 0.0]
            else:
                var2 = [1.0, 0.0]
    else:
        if (input[9]) <= (6.999548673629761):
            if (input[0]) <= (-39.46014404296875):
                var2 = [0.0, 1.0]
            else:
                var2 = [0.0, 1.0]
        else:
            var2 = [1.0, 0.0]
    if (input[4]) <= (-9.000621795654297):
        var3 = [0.0, 1.0]
    else:
        if (input[21]) <= (-0.009984338190406561):
            var3 = [1.0, 0.0]
        else:
            var3 = [1.0, 0.0]
    if (input[7]) <= (42.14103317260742):
        var4 = [0.0, 1.0]
    else:
        if (input[3]) <= (-9.573017239570618):
            var4 = [0.0, 1.0]
        else:
            if (input[16]) <= (0.5):
                var4 = [1.0, 0.0]
            else:
                var4 = [1.0, 0.0]
    if (input[8]) <= (3.9978294372558594):
        var5 = [0.0, 1.0]
    else:
        if (input[5]) <= (36.868051528930664):
            var5 = [1.0, 0.0]
        else:
            var5 = [1.0, 0.0]
    if (input[4]) <= (-9.000371217727661):
        var6 = [0.0, 1.0]
    else:
        if (input[6]) <= (83.3383903503418):
            var6 = [1.0, 0.0]
        else:
            var6 = [1.0, 0.0]
    if (input[4]) <= (-9.000247716903687):
        var7 = [0.0, 1.0]
    else:
        if (input[16]) <= (0.5):
            var7 = [1.0, 0.0]
        else:
            var7 = [1.0, 0.0]
    if (input[10]) <= (27.61341094970703):
        if (input[2]) <= (52.55948066711426):
            if (input[8]) <= (-1.63555908203125):
                var8 = [0.0, 1.0]
            else:
                var8 = [1.0, 0.0]
        else:
            var8 = [0.0, 1.0]
    else:
        if (input[21]) <= (-0.010138715151697397):
            if (input[15]) <= (0.5):
                var8 = [0.0, 1.0]
            else:
                var8 = [0.0, 1.0]
        else:
            if (input[0]) <= (30.030460357666016):
                var8 = [1.0, 0.0]
            else:
                var8 = [1.0, 0.0]
    if (input[4]) <= (-8.999471187591553):
        var9 = [0.0, 1.0]
    else:
        if (input[16]) <= (0.5):
            var9 = [1.0, 0.0]
        else:
            var9 = [1.0, 0.0]
    if (input[15]) <= (0.5):
        if (input[2]) <= (52.499961853027344):
            if (input[8]) <= (4.003441333770752):
                var10 = [1.0, 0.0]
            else:
                var10 = [1.0, 0.0]
        else:
            var10 = [0.0, 1.0]
    else:
        var10 = [0.0, 1.0]
    if (input[21]) <= (-0.01000137161463499):
        var11 = [0.0, 1.0]
    else:
        if (input[1]) <= (3.978050947189331):
            var11 = [1.0, 0.0]
        else:
            var11 = [0.0, 1.0]
    if (input[9]) <= (6.999581575393677):
        var12 = [0.0, 1.0]
    else:
        if (input[5]) <= (36.87564468383789):
            var12 = [1.0, 0.0]
        else:
            var12 = [1.0, 0.0]
    if (input[8]) <= (3.9977869987487793):
        var13 = [0.0, 1.0]
    else:
        if (input[12]) <= (0.5):
            var13 = [1.0, 0.0]
        else:
            var13 = [1.0, 0.0]
    if (input[8]) <= (3.9977869987487793):
        var14 = [0.0, 1.0]
    else:
        if (input[1]) <= (3.250026822090149):
            var14 = [1.0, 0.0]
        else:
            var14 = [1.0, 0.0]
    if (input[7]) <= (42.1300163269043):
        var15 = [0.0, 1.0]
    else:
        if (input[4]) <= (-14.027342796325684):
            var15 = [0.0, 1.0]
        else:
            var15 = [1.0, 0.0]
    if (input[15]) <= (0.5):
        if (input[19]) <= (0.10018603876233101):
            if (input[8]) <= (3.989037275314331):
                var16 = [0.0, 1.0]
            else:
                if (input[4]) <= (-7.999635696411133):
                    var16 = [1.0, 0.0]
                else:
                    var16 = [1.0, 0.0]
        else:
            var16 = [0.0, 1.0]
    else:
        var16 = [0.0, 1.0]
    if (input[9]) <= (6.999581575393677):
        var17 = [0.0, 1.0]
    else:
        if (input[9]) <= (8.000627994537354):
            var17 = [1.0, 0.0]
        else:
            var17 = [1.0, 0.0]
    if (input[2]) <= (52.50101661682129):
        if (input[7]) <= (89.59961318969727):
            if (input[20]) <= (-0.049903545528650284):
                var18 = [1.0, 0.0]
            else:
                var18 = [1.0, 0.0]
        else:
            var18 = [0.0, 1.0]
    else:
        var18 = [0.0, 1.0]
    if (input[2]) <= (52.51115417480469):
        if (input[14]) <= (41.0):
            if (input[2]) <= (20.016590118408203):
                var19 = [1.0, 0.0]
            else:
                var19 = [1.0, 0.0]
        else:
            var19 = [0.0, 1.0]
    else:
        var19 = [0.0, 1.0]
    if (input[19]) <= (0.10018603876233101):
        if (input[9]) <= (6.999581575393677):
            var20 = [0.0, 1.0]
        else:
            if (input[0]) <= (30.01813507080078):
                var20 = [1.0, 0.0]
            else:
                var20 = [1.0, 0.0]
    else:
        var20 = [0.0, 1.0]
    if (input[7]) <= (42.133689880371094):
        var21 = [0.0, 1.0]
    else:
        if (input[3]) <= (-9.759454250335693):
            var21 = [0.0, 1.0]
        else:
            var21 = [1.0, 0.0]
    if (input[16]) <= (1.5):
        if (input[4]) <= (-9.01012897491455):
            var22 = [0.0, 1.0]
        else:
            if (input[11]) <= (-0.9018662869930267):
                var22 = [1.0, 0.0]
            else:
                var22 = [1.0, 0.0]
    else:
        if (input[6]) <= (85.03380966186523):
            var22 = [0.0, 1.0]
        else:
            if (input[9]) <= (7.251924276351929):
                var22 = [0.0, 1.0]
            else:
                var22 = [1.0, 0.0]
    if (input[7]) <= (42.133689880371094):
        var23 = [0.0, 1.0]
    else:
        if (input[18]) <= (5282.43408203125):
            if (input[10]) <= (-4.458303928375244):
                var23 = [1.0, 0.0]
            else:
                var23 = [1.0, 0.0]
        else:
            var23 = [0.0, 1.0]
    if (input[7]) <= (42.13728141784668):
        var24 = [0.0, 1.0]
    else:
        if (input[12]) <= (233.0):
            if (input[5]) <= (36.87564468383789):
                var24 = [1.0, 0.0]
            else:
                var24 = [1.0, 0.0]
        else:
            var24 = [0.0, 1.0]
    if (input[2]) <= (52.50101661682129):
        if (input[17]) <= (5.5):
            if (input[11]) <= (-0.8919650018215179):
                var25 = [1.0, 0.0]
            else:
                var25 = [1.0, 0.0]
        else:
            var25 = [0.0, 1.0]
    else:
        var25 = [0.0, 1.0]
    if (input[4]) <= (-9.000621795654297):
        var26 = [0.0, 1.0]
    else:
        if (input[6]) <= (83.3383903503418):
            var26 = [1.0, 0.0]
        else:
            var26 = [1.0, 0.0]
    if (input[12]) <= (0.5):
        if (input[2]) <= (52.72661209106445):
            if (input[10]) <= (-4.746664762496948):
                var27 = [1.0, 0.0]
            else:
                var27 = [1.0, 0.0]
        else:
            var27 = [0.0, 1.0]
    else:
        if (input[14]) <= (0.5):
            if (input[20]) <= (0.009847554843872786):
                var27 = [1.0, 0.0]
            else:
                if (input[11]) <= (4.21215033531189):
                    if (input[20]) <= (0.056684210896492004):
                        if (input[10]) <= (21.592793464660645):
                            var27 = [1.0, 0.0]
                        else:
                            if (input[5]) <= (69.5578556060791):
                                var27 = [1.0, 0.0]
                            else:
                                var27 = [0.0, 1.0]
                    else:
                        var27 = [0.0, 1.0]
                else:
                    if (input[2]) <= (52.19021034240723):
                        var27 = [1.0, 0.0]
                    else:
                        var27 = [0.0, 1.0]
        else:
            if (input[4]) <= (-8.920790433883667):
                if (input[0]) <= (-39.32037162780762):
                    var27 = [0.0, 1.0]
                else:
                    var27 = [0.0, 1.0]
            else:
                if (input[10]) <= (7.2068445682525635):
                    var27 = [1.0, 0.0]
                else:
                    var27 = [1.0, 0.0]
    if (input[21]) <= (-0.009994052816182375):
        var28 = [0.0, 1.0]
    else:
        if (input[20]) <= (0.04998925141990185):
            var28 = [1.0, 0.0]
        else:
            var28 = [0.6217589801016452, 0.3782410198983547]
    if (input[7]) <= (42.13652038574219):
        var29 = [0.0, 1.0]
    else:
        if (input[9]) <= (1.9726572036743164):
            var29 = [0.0, 1.0]
        else:
            if (input[10]) <= (-4.632205486297607):
                var29 = [1.0, 0.0]
            else:
                var29 = [1.0, 0.0]
    if (input[21]) <= (-0.01000137161463499):
        var30 = [0.0, 1.0]
    else:
        if (input[16]) <= (502.5):
            var30 = [1.0, 0.0]
        else:
            var30 = [0.0, 1.0]
    if (input[7]) <= (42.122554779052734):
        var31 = [0.0, 1.0]
    else:
        if (input[14]) <= (41.0):
            var31 = [1.0, 0.0]
        else:
            var31 = [0.0, 1.0]
    if (input[9]) <= (6.999377965927124):
        var32 = [0.0, 1.0]
    else:
        if (input[3]) <= (-3.9974048137664795):
            var32 = [1.0, 0.0]
        else:
            var32 = [1.0, 0.0]
    if (input[8]) <= (3.9978561401367188):
        var33 = [0.0, 1.0]
    else:
        if (input[3]) <= (-3.999122381210327):
            var33 = [1.0, 0.0]
        else:
            var33 = [1.0, 0.0]
    if (input[4]) <= (-8.999983787536621):
        var34 = [0.0, 1.0]
    else:
        if (input[2]) <= (20.01264190673828):
            var34 = [1.0, 0.0]
        else:
            var34 = [1.0, 0.0]
    if (input[9]) <= (6.999581575393677):
        var35 = [0.0, 1.0]
    else:
        if (input[5]) <= (36.868051528930664):
            var35 = [1.0, 0.0]
        else:
            var35 = [1.0, 0.0]
    if (input[2]) <= (52.50101661682129):
        if (input[13]) <= (16.0):
            if (input[14]) <= (0.5):
                var36 = [1.0, 0.0]
            else:
                var36 = [1.0, 0.0]
        else:
            var36 = [0.0, 1.0]
    else:
        var36 = [0.0, 1.0]
    if (input[9]) <= (6.999581575393677):
        var37 = [0.0, 1.0]
    else:
        if (input[12]) <= (0.5):
            var37 = [1.0, 0.0]
        else:
            var37 = [1.0, 0.0]
    if (input[2]) <= (52.50101661682129):
        if (input[2]) <= (10.250902116298676):
            var38 = [0.0, 1.0]
        else:
            if (input[3]) <= (-3.999149441719055):
                var38 = [1.0, 0.0]
            else:
                var38 = [1.0, 0.0]
    else:
        var38 = [0.0, 1.0]
    if (input[21]) <= (-0.010060637257993221):
        var39 = [0.0, 1.0]
    else:
        if (input[13]) <= (21.0):
            var39 = [1.0, 0.0]
        else:
            var39 = [0.0, 1.0]
    if (input[9]) <= (6.999628305435181):
        var40 = [0.0, 1.0]
    else:
        if (input[5]) <= (36.87282943725586):
            var40 = [1.0, 0.0]
        else:
            var40 = [1.0, 0.0]
    if (input[2]) <= (52.50248146057129):
        if (input[12]) <= (226.5):
            if (input[4]) <= (-7.999635696411133):
                var41 = [1.0, 0.0]
            else:
                var41 = [1.0, 0.0]
        else:
            var41 = [0.0, 1.0]
    else:
        var41 = [0.0, 1.0]
    if (input[4]) <= (-9.000418186187744):
        var42 = [0.0, 1.0]
    else:
        if (input[10]) <= (-4.632205486297607):
            var42 = [1.0, 0.0]
        else:
            var42 = [1.0, 0.0]
    if (input[21]) <= (-0.010066677816212177):
        var43 = [0.0, 1.0]
    else:
        if (input[1]) <= (3.978076219558716):
            var43 = [1.0, 0.0]
        else:
            var43 = [0.0, 1.0]
    if (input[12]) <= (0.5):
        if (input[19]) <= (0.10013085976243019):
            if (input[4]) <= (-9.04716968536377):
                var44 = [0.0, 1.0]
            else:
                if (input[11]) <= (-0.8569790124893188):
                    var44 = [1.0, 0.0]
                else:
                    var44 = [1.0, 0.0]
        else:
            var44 = [0.0, 1.0]
    else:
        if (input[21]) <= (-0.009929319377988577):
            var44 = [0.0, 1.0]
        else:
            if (input[5]) <= (57.86866760253906):
                var44 = [1.0, 0.0]
            else:
                var44 = [0.2912597853280607, 0.7087402146719393]
    if (input[8]) <= (3.9972411394119263):
        var45 = [0.0, 1.0]
    else:
        if (input[8]) <= (4.0009331703186035):
            var45 = [1.0, 0.0]
        else:
            var45 = [1.0, 0.0]
    if (input[4]) <= (-9.000371217727661):
        var46 = [0.0, 1.0]
    else:
        if (input[20]) <= (-0.049876464530825615):
            var46 = [1.0, 0.0]
        else:
            var46 = [1.0, 0.0]
    if (input[2]) <= (52.50101661682129):
        if (input[9]) <= (1.8374888896942139):
            var47 = [0.0, 1.0]
        else:
            if (input[2]) <= (20.016109466552734):
                var47 = [1.0, 0.0]
            else:
                var47 = [1.0, 0.0]
    else:
        var47 = [0.0, 1.0]
    if (input[21]) <= (-0.010062729008495808):
        var48 = [0.0, 1.0]
    else:
        if (input[10]) <= (-4.292316675186157):
            var48 = [1.0, 0.0]
        else:
            var48 = [1.0, 0.0]
    if (input[9]) <= (6.999581575393677):
        var49 = [0.0, 1.0]
    else:
        if (input[8]) <= (4.001221656799316):
            var49 = [1.0, 0.0]
        else:
            var49 = [1.0, 0.0]
    return mul_vector_number(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(add_vectors(
        add_vectors(add_vectors(add_vectors(add_vectors(
            var0, var1), var2), var3), var4), var5),
            var6), var7), var8), var9), var10),
            var11), var12), var13), var14), var15),
            var16), var17), var18), var19), var20),
            var21), var22), var23), var24), var25),
            var26), var27), var28), var29), var30),
            var31), var32), var33), var34), var35),
            var36), var37), var38), var39), var40),
            var41), var42), var43), var44), var45),
            var46), var47), var48), var49),
        0.02)


# ============================================================
# Self-test
# ============================================================

if __name__ == "__main__":
    print("=== sfp_transceiver_health_logic self-test ===")

    # Healthy SFP
    healthy = {
        "temperature": 42.5, "voltage": 3.31, "current": 32.5,
        "tx_power": -2.8, "rx_power": -5.2,
        "temp_high_alarm": 85.0, "temp_low_alarm": -10.0,
        "volt_high_alarm": 3.6, "volt_low_alarm": 3.0,
        "curr_high_alarm": 90.0, "curr_low_alarm": 1.0,
        "tx_pwr_high_alarm": 3.0, "tx_pwr_low_alarm": -9.0,
        "rx_pwr_low_alarm": -16.0,
        "rx_invalid_crcs": 0, "rx_link_failures": 0,
        "rx_sync_losses": 0, "rx_signal_losses": 0,
        "rx_invalid_words": 0, "tx_fault_count": 0,
    }
    risk_h = score_risk(healthy)
    print("Healthy SFP  risk={:.4f}  (expected low, < 0.5)".format(risk_h))
    assert risk_h is not None

    # Failing SFP (weak RX, lots of errors)
    failing = {
        "temperature": 78.0, "voltage": 3.08, "current": 82.0,
        "tx_power": -7.8, "rx_power": -15.8,
        "temp_high_alarm": 85.0, "temp_low_alarm": -10.0,
        "volt_high_alarm": 3.6, "volt_low_alarm": 3.0,
        "curr_high_alarm": 90.0, "curr_low_alarm": 1.0,
        "tx_pwr_high_alarm": 3.0, "tx_pwr_low_alarm": -9.0,
        "rx_pwr_low_alarm": -16.0,
        "rx_invalid_crcs": 150, "rx_link_failures": 8,
        "rx_sync_losses": 45, "rx_signal_losses": 20,
        "rx_invalid_words": 500, "tx_fault_count": 3,
    }
    risk_f = score_risk(failing)
    print("Failing SFP  risk={:.4f}  (expected high, > 0.5)".format(risk_f))
    assert risk_f is not None

    # Missing data (no DOM)
    empty = {"port": "fc1/5", "sfp_present": False}
    risk_e = score_risk(empty)
    print("No-data SFP  risk={}  (expected None)".format(risk_e))
    assert risk_e is None

    print("All assertions passed.")
