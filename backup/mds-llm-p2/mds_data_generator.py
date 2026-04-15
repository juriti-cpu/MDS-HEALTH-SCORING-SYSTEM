#!/usr/bin/env python3
"""
Improved MDS telemetry generator with realistic distributions.

Key improvements:
1. Beta/Gamma distributions for skewed real-world metrics
2. Diurnal patterns (time-of-day load variation)
3. Correlated feature generation (blocked time drives multiple observables)
4. Heavy-tailed distributions for bursty network events
5. Realistic state dwell times (exponential transitions)
"""
from collections import deque
import numpy as np
import pandas as pd

np.random.seed(42)

POLL_INTERVAL_SEC = 20
HISTORY_SAMPLES = 6  # 2 minutes at 20s polling
HORIZONS_SEC = [60, 180, 300]  # 1m, 3m, 5m
REQUIRED_PERSIST_STEPS = 3  # 3 * 20s = 60s sustained condition
POLL_WINDOW_MS = POLL_INTERVAL_SEC * 1000.0

NUM_PORTS = 24
STEPS_PER_PORT = 300  # Increased for better pattern capture

STATES = ["healthy", "oversubscribed", "slow_drain"]

# More realistic state transition dynamics with exponential dwell times
# Target: ~80% healthy, ~12% oversub, ~8% slow_drain at steady state
STATE_CONFIG = {
    "healthy": {
        "mean_dwell_steps": 120,  # ~40 minutes average healthy stretch
        "next_state_probs": {"healthy": 0.0, "oversubscribed": 0.70, "slow_drain": 0.30},
        # Beta distribution for blocked time (α=2, β=20 → right-skewed, mostly low)
        "blocked_alpha": 2.0,
        "blocked_beta": 20.0,
        "blocked_scale": 500.0,  # max ~500ms typical
        # Utilization: Beta(α=3, β=5) → moderate, some variance
        "util_alpha_dist": 3.0,
        "util_beta_dist": 5.0,
        "util_scale": 70.0,  # 0-70% util range
        "burst_factor": 1.0,
    },
    "oversubscribed": {
        "mean_dwell_steps": 15,  # ~5 minutes (bursty, brief)
        "next_state_probs": {"healthy": 0.80, "oversubscribed": 0.0, "slow_drain": 0.20},
        # Gamma distribution for blocked time — higher scale for stronger BB credit starvation
        "blocked_shape": 4.0,
        "blocked_scale": 1200.0,
        "blocked_max": 8000.0,
        # Very high utilization: Beta(α=12, β=1.5) → strongly left-skewed, near 100%
        "util_alpha_dist": 12.0,
        "util_beta_dist": 1.5,
        "util_scale": 100.0,
        "burst_factor": 3.5,  # Very bursty — key differentiator from healthy high-util
    },
    "slow_drain": {
        "mean_dwell_steps": 20,  # ~7 minutes (sustained but not forever)
        "next_state_probs": {"healthy": 0.75, "oversubscribed": 0.25, "slow_drain": 0.0},
        # Very high blocked time: Gamma(shape=5, scale=3000) → sustained high
        "blocked_shape": 5.0,
        "blocked_scale": 3000.0,
        "blocked_max": 19000.0,
        # Low-moderate util (congestion not from volume): Beta(α=3, β=4)
        "util_alpha_dist": 3.0,
        "util_beta_dist": 4.0,
        "util_scale": 60.0,
        "burst_factor": 1.1,
    },
}


def _clamp(value, low, high):
    return max(low, min(high, value))


def _mean(values):
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def _std(values):
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=float)
    return float(arr.std())


def _percentile(values, pct):
    if not values:
        return 0.0
    vals = sorted(values)
    k = (len(vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return float(vals[f])
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return float(d0 + d1)


def _slope_per_min(values, interval_sec):
    if len(values) < 2:
        return 0.0
    minutes = (len(values) - 1) * (interval_sec / 60.0)
    if minutes <= 0:
        return 0.0
    return (values[-1] - values[0]) / minutes


def diurnal_multiplier(step):
    """Simulates daily traffic patterns (peak business hours)."""
    hour_of_day = (step * POLL_INTERVAL_SEC / 3600.0) % 24
    # Peak at 10am-4pm (hours 10-16), low at night (2am-6am)
    if 10 <= hour_of_day < 16:
        return 1.3  # 30% higher load during peak
    elif 2 <= hour_of_day < 6:
        return 0.6  # 40% lower at night
    return 1.0


def sample_blocked_time(state, step):
    """Sample blocked time using realistic distributions."""
    cfg = STATE_CONFIG[state]
    diurnal = diurnal_multiplier(step)
    
    if state == "healthy":
        # Beta distribution: right-skewed, mostly low values
        beta_sample = np.random.beta(cfg["blocked_alpha"], cfg["blocked_beta"])
        blocked_ms = beta_sample * cfg["blocked_scale"] * diurnal
    else:
        # Gamma distribution: heavy-tailed for congestion states
        gamma_sample = np.random.gamma(cfg["blocked_shape"], cfg["blocked_scale"])
        blocked_ms = min(gamma_sample, cfg["blocked_max"]) * diurnal
    
    return _clamp(blocked_ms, 0.0, POLL_WINDOW_MS)


def sample_utilization(state, step):
    """Sample link utilization using Beta distributions."""
    cfg = STATE_CONFIG[state]
    diurnal = diurnal_multiplier(step)
    
    beta_sample = np.random.beta(cfg["util_alpha_dist"], cfg["util_beta_dist"])
    util_pct = beta_sample * cfg["util_scale"] * diurnal
    
    return _clamp(util_pct, 0.0, 100.0)


def next_state_transition(current_state, steps_in_state):
    """Determine next state using geometric dwell time + Markov transitions.

    Uses a constant hazard rate (memoryless) so the mean dwell equals
    ``mean_dwell_steps`` from STATE_CONFIG.  This produces a geometric
    distribution for dwell times:  P(leave at step k) = (1-p)^(k-1) * p
    where p = 1 / mean_dwell_steps.
    """
    cfg = STATE_CONFIG[current_state]

    # Constant hazard rate → geometric dwell with true mean = mean_dwell_steps
    p_leave = 1.0 / cfg["mean_dwell_steps"]

    if np.random.rand() > p_leave:
        return current_state  # Stay in current state
    
    # Transition to next state
    next_probs = cfg["next_state_probs"]
    next_states = [s for s in STATES if s != current_state]
    probs = [next_probs[s] for s in next_states]
    probs = np.array(probs) / sum(probs)  # Normalize
    
    return np.random.choice(next_states, p=probs)


rows = []

for port_idx in range(1, NUM_PORTS + 1):
    port = "fc1/{}".format(port_idx)
    
    # Initialize state with realistic starting distribution
    state = np.random.choice(STATES, p=[0.90, 0.06, 0.04])  # Mostly healthy
    steps_in_state = 0
    
    history = deque(maxlen=HISTORY_SAMPLES)
    port_rows = []

    # Per-port diversity: each port gets its own AR(1) coefficient and
    # a noise multiplier so the synthetic fleet has realistic port-to-port
    # variability rather than identical noise characteristics.
    ar_coef = float(np.random.uniform(0.65, 0.85))          # U(0.65, 0.85)
    port_noise_mult = float(np.random.beta(5, 2) * 0.6 + 0.7)  # Beta(5,2)→(0.7,1.3)

    # Temporal continuity via AR(1) process
    blocked_ms = sample_blocked_time(state, 0)
    util_pct = sample_utilization(state, 0)

    for step in range(STEPS_PER_PORT):
        # State transitions with exponential dwell time
        new_state = next_state_transition(state, steps_in_state)
        if new_state != state:
            steps_in_state = 0
            state = new_state
        else:
            steps_in_state += 1

        # Sample new targets from realistic distributions
        blocked_ms_target = sample_blocked_time(state, step)
        util_target = sample_utilization(state, step)
        
        cfg = STATE_CONFIG[state]
        burst = cfg["burst_factor"] * np.random.lognormal(0, 0.3) * port_noise_mult
        
        # AR(1) process for smooth temporal evolution.
        # ar_coef is port-specific — each port has its own autocorrelation
        # character, matching real-world port-level diversity.
        blocked_ms = ar_coef * blocked_ms + (1 - ar_coef) * blocked_ms_target
        util_pct = ar_coef * util_pct + (1 - ar_coef) * util_target
        
        blocked_ms = _clamp(blocked_ms, 0.0, POLL_WINDOW_MS)
        util_pct = _clamp(util_pct, 0.0, 100.0)

        # Derive observables from blocked time (correlated features)
        txwait_pct_poll = _clamp((blocked_ms / POLL_WINDOW_MS) * 100.0, 0.0, 100.0)
        
        # 1-second view with burst noise (heavy-tailed)
        blocked_ms_per_1s = blocked_ms / float(POLL_INTERVAL_SEC)
        burst_noise = np.random.lognormal(0, 0.5) if state != "healthy" else 1.0
        txwait_1s_ms = blocked_ms_per_1s * burst * burst_noise
        
        # Add measurement noise (Poisson-like jumps)
        if state == "oversubscribed":
            txwait_1s_ms *= np.random.gamma(2.0, 0.5)  # More variability
        
        txwait_1s_ms = _clamp(txwait_1s_ms + np.random.normal(0, 15.0), 0.0, 1000.0)
        txwait_pct_1s = _clamp((txwait_1s_ms / 1000.0) * 100.0, 0.0, 100.0)

        # Slowport delay: threshold + quadratic relationship with blocked time
        if txwait_1s_ms <= 10.0:
            slowport_oper_delay_ms = np.random.exponential(1.0)
        else:
            base_delay = (txwait_1s_ms - 10.0) ** 1.2 * 0.015  # Nonlinear growth
            slowport_oper_delay_ms = _clamp(base_delay * np.random.lognormal(0, 0.4), 0.0, 250.0)

        # Slowport count: Poisson with rate depending on delay
        if slowport_oper_delay_ms < 10.0:
            slowport_delta = np.random.poisson(0.02)
        elif slowport_oper_delay_ms < 50.0:
            slowport_delta = np.random.poisson(0.35)
        else:
            slowport_delta = np.random.poisson(2.2)

        # Credit-not-available: threshold-driven Poisson + false positives
        if txwait_1s_ms < 100.0:
            credit_lambda = 0.05
        elif txwait_1s_ms < 300.0:
            credit_lambda = 1.2
        else:
            credit_lambda = 7.0
        
        credit_true = np.random.poisson(credit_lambda)
        
        # Sampling artifacts (false negatives/positives)
        miss_prob = 0.08 if state != "slow_drain" else 0.04
        if np.random.rand() < miss_prob:
            credit_delta = float(max(0, credit_true - np.random.poisson(max(1.0, credit_true * 0.5))))
        else:
            credit_delta = float(credit_true)
        
        if np.random.rand() < 0.02:  # Occasional false positive
            credit_delta += np.random.poisson(1.5)

        # Transition-to-zero: correlated with blocked time + bursts
        tx_b2b_zero_lambda = 0.1 + (blocked_ms / 1000.0) * burst
        tx_b2b_zero_delta = np.random.poisson(max(0.05, tx_b2b_zero_lambda))

        # Timeout discards: only in severe congestion (Poisson, heavy-tail)
        if blocked_ms < 2500.0:
            timeout_lambda = 0.01
        else:
            timeout_lambda = ((blocked_ms - 2500.0) / 2000.0) ** 1.5 * 0.5
        timeout_discards_delta = np.random.poisson(timeout_lambda)

        # OBFL events: correlated with txwait, log-normal duration
        if txwait_1s_ms < 40.0:
            obfl_lambda = 0.0
        else:
            obfl_lambda = ((txwait_1s_ms - 40.0) / 150.0) * burst
        
        obfl_event_count = np.random.poisson(max(0.0, obfl_lambda))

        if obfl_event_count <= 0:
            obfl_txwait_delta_ms = 0.0
        else:
            # Duration per event: log-normal (heavy tail)
            per_event = np.random.lognormal(np.log(blocked_ms * 0.7), 0.6, size=int(obfl_event_count))
            obfl_txwait_delta_ms = float(np.sum(per_event))

        # Independent Gaussian measurement noise on all continuous observables.
        # Magnitude is scaled by port_noise_mult so each port in the fleet
        # has its own sensor-quality characteristic, improving generalisation.
        _meas_scale = port_noise_mult
        txwait_pct_1s      = _clamp(txwait_pct_1s      + np.random.normal(0, 0.3 * _meas_scale), 0.0, 100.0)
        txwait_pct_poll    = _clamp(txwait_pct_poll    + np.random.normal(0, 0.2 * _meas_scale), 0.0, 100.0)
        slowport_oper_delay_ms = _clamp(slowport_oper_delay_ms + np.random.normal(0, 0.5 * _meas_scale), 0.0, 250.0)
        obfl_txwait_delta_ms   = max(0.0, obfl_txwait_delta_ms + np.random.normal(0, 2.0 * _meas_scale))

        history.append({
            "txwait_pct_1s": txwait_pct_1s,
            "txwait_pct_poll": txwait_pct_poll,
            "slowport_oper_delay_ms": slowport_oper_delay_ms,
            "slowport_count_delta": float(slowport_delta),
            "credit_not_avail_delta": float(credit_delta),
            "tx_b2b_zero_delta": float(tx_b2b_zero_delta),
            "timeout_discards_delta": float(timeout_discards_delta),
            "link_util": util_pct,
            "obfl_txwait_delta_ms": obfl_txwait_delta_ms,
            "obfl_event_count": float(obfl_event_count),
        })

        txwait_vals = [h["txwait_pct_1s"] for h in history]
        util_vals = [h["link_util"] for h in history]

        util_mean_2m = _mean(util_vals)
        util_p95_2m = _percentile(util_vals, 95.0)

        port_rows.append({
            "port": port,
            "step": step,
            "state": state,
            "steps_in_state": steps_in_state,
            "txwait_pct_1s": txwait_pct_1s,
            "txwait_pct_poll": txwait_pct_poll,
            "txwait_pct_1s_slope_2m": _slope_per_min(txwait_vals, POLL_INTERVAL_SEC),
            "txwait_std_2m": _std(txwait_vals),
            "slowport_oper_delay_ms": slowport_oper_delay_ms,
            "slowport_count_delta_2m": sum(h["slowport_count_delta"] for h in history),
            "credit_not_avail_delta_2m": sum(h["credit_not_avail_delta"] for h in history),
            "tx_b2b_zero_delta_2m": sum(h["tx_b2b_zero_delta"] for h in history),
            "timeout_discards_delta_2m": sum(h["timeout_discards_delta"] for h in history),
            "link_util_mean_2m": util_mean_2m,
            "link_util_p95_2m": util_p95_2m,
            "link_util_spikiness_2m": util_p95_2m - util_mean_2m,
            "obfl_txwait_delta_ms_2m": sum(h["obfl_txwait_delta_ms"] for h in history),
            "obfl_event_count_2m": sum(h["obfl_event_count"] for h in history),
        })

    # Horizon labels (predictive, not same-step classification).
    states_per_step = [r["state"] for r in port_rows]
    total_steps = len(port_rows)
    for idx, row in enumerate(port_rows):
        row["label_risk"] = 1 if row["state"] in ("oversubscribed", "slow_drain") else 0

        max_steps = int(max(HORIZONS_SEC) / POLL_INTERVAL_SEC)
        future_states_all = states_per_step[idx + 1: idx + 1 + max_steps]

        for horizon_sec in HORIZONS_SEC:
            horizon_steps = int(horizon_sec / POLL_INTERVAL_SEC)
            future_states = future_states_all[:horizon_steps]

            # Persistence-aware labels: require N consecutive steps within horizon.
            max_oversub_run = 0
            max_slow_run = 0
            current_oversub_run = 0
            current_slow_run = 0
            for s in future_states:
                if s == "oversubscribed":
                    current_oversub_run += 1
                else:
                    if current_oversub_run > max_oversub_run:
                        max_oversub_run = current_oversub_run
                    current_oversub_run = 0

                if s == "slow_drain":
                    current_slow_run += 1
                else:
                    if current_slow_run > max_slow_run:
                        max_slow_run = current_slow_run
                    current_slow_run = 0

            if current_oversub_run > max_oversub_run:
                max_oversub_run = current_oversub_run
            if current_slow_run > max_slow_run:
                max_slow_run = current_slow_run

            oversub_label = 1 if max_oversub_run >= REQUIRED_PERSIST_STEPS else 0
            slow_label = 1 if max_slow_run >= REQUIRED_PERSIST_STEPS else 0
            risk_label = 1 if (oversub_label or slow_label) else 0

            row["label_oversub_within_{}s".format(horizon_sec)] = oversub_label
            row["label_slowdrain_within_{}s".format(horizon_sec)] = slow_label
            row["label_risk_within_{}s".format(horizon_sec)] = risk_label

        row["future_horizon_steps"] = min(max_steps, max(0, total_steps - idx - 1))
        row["label_valid_full_horizon"] = 1 if row["future_horizon_steps"] == max_steps else 0

        # Back-compat aliases for the largest horizon (5 minutes).
        row["label_oversub_soon"] = row["label_oversub_within_{}s".format(max(HORIZONS_SEC))]
        row["label_slowdrain_soon"] = row["label_slowdrain_within_{}s".format(max(HORIZONS_SEC))]

    rows.extend(port_rows)


df = pd.DataFrame(rows)
df.to_csv("mds_telemetry.csv", index=False)

print(
    "Dataset 'mds_telemetry.csv' created "
    "with {} rows and {} columns.".format(len(df), len(df.columns))
)
