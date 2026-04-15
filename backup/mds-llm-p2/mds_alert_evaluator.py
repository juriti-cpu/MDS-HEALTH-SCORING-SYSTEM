#!/usr/bin/env python3
"""
Offline evaluator for alert gating behavior.

This replays the same K-of-N + hysteresis style logic used on-switch and
reports event-level early-warning metrics.
"""

import pandas as pd


DEFAULT_ALERT_PROFILE = {
    60: {
        "oversub": {"window": 3, "enter_k": 2, "clear_polls": 3, "clear_margin": 0.10, "critical_thr": 0.92},
        "slowdrain": {"window": 5, "enter_k": 2, "clear_polls": 5, "clear_margin": 0.12, "critical_thr": 0.88},
    },
    180: {
        "oversub": {"window": 3, "enter_k": 2, "clear_polls": 3, "clear_margin": 0.08, "critical_thr": 0.90},
        "slowdrain": {"window": 5, "enter_k": 3, "clear_polls": 5, "clear_margin": 0.12, "critical_thr": 0.86},
    },
    300: {
        "oversub": {"window": 5, "enter_k": 3, "clear_polls": 4, "clear_margin": 0.05, "critical_thr": 0.88},
        "slowdrain": {"window": 5, "enter_k": 3, "clear_polls": 5, "clear_margin": 0.10, "critical_thr": 0.84},
    },
}

ALERT_FAST_SLOPE_MIN = 0.0
ALERT_FAST_SLOPE_HIGH = 8.0
DEFAULT_POLL_INTERVAL_SEC = 20
DEFAULT_FLAP_GAP_SEC = 300


def _to_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return float(default)


def _to_int(value, default=0):
    try:
        return int(value)
    except Exception:
        return int(default)


def _mean(values):
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def _percentile(values, pct):
    if not values:
        return 0.0
    vals = sorted(float(v) for v in values)
    k = (len(vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return float(vals[f])
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return float(d0 + d1)


def _profile_for(alert_profile, horizon_sec, signal_type):
    if alert_profile is None:
        alert_profile = DEFAULT_ALERT_PROFILE
    if horizon_sec in alert_profile and signal_type in alert_profile[horizon_sec]:
        return horizon_sec, dict(alert_profile[horizon_sec][signal_type])
    nearest = sorted(alert_profile.keys(), key=lambda x: abs(int(x) - int(horizon_sec)))[0]
    return int(nearest), dict(alert_profile[nearest][signal_type])


def _simulate_port_alerts(
    df_port,
    score_col,
    threshold,
    horizon_sec,
    signal_type,
    alert_profile,
    flap_gap_sec,
    poll_interval_sec,
):
    gate_horizon, gate_profile = _profile_for(alert_profile, horizon_sec, signal_type)
    window = _to_int(gate_profile.get("window", 3), 3)
    enter_k = _to_int(gate_profile.get("enter_k", 2), 2)
    clear_polls = _to_int(gate_profile.get("clear_polls", 3), 3)
    clear_margin = _to_float(gate_profile.get("clear_margin", 0.10), 0.10)
    critical_thr = _to_float(gate_profile.get("critical_thr", 0.90), 0.90)

    clear_thr = max(0.05, _to_float(threshold, 0.50) - clear_margin)
    votes = []
    clear_streak = 0
    state = "healthy"

    records = []
    episode_start = None
    episode_end = None
    episodes = []

    rows = df_port.sort_values("step").to_dict("records")
    for row in rows:
        step = _to_int(row.get("step"), 0)
        score = _to_float(row.get(score_col), 0.0)
        slope = _to_float(row.get("txwait_pct_1s_slope_2m"), 0.0)

        enter_hit = score >= threshold
        clear_hit = score >= clear_thr
        votes.append(1 if enter_hit else 0)
        if len(votes) > window:
            votes.pop(0)
        enter_votes = int(sum(votes))
        vote_len = len(votes)

        fast_escalate = (
            score >= critical_thr
            and slope > ALERT_FAST_SLOPE_MIN
            and (slope >= ALERT_FAST_SLOPE_HIGH or enter_hit)
        )

        prev_state = state
        if prev_state == "suspect":
            if clear_hit:
                clear_streak = 0
                state = "suspect"
            else:
                clear_streak += 1
                state = "healthy" if clear_streak >= clear_polls else "suspect"
        else:
            clear_streak = 0
            state = "suspect" if (fast_escalate or enter_votes >= enter_k) else "healthy"

        enter_evt = 1 if (prev_state != "suspect" and state == "suspect") else 0
        exit_evt = 1 if (prev_state == "suspect" and state != "suspect") else 0
        alert_state = 1 if state == "suspect" else 0

        if enter_evt:
            episode_start = step
        if exit_evt and episode_start is not None:
            episode_end = step
            episodes.append(
                {
                    "start_step": int(episode_start),
                    "end_step": int(episode_end),
                    "duration_polls": int(max(1, episode_end - episode_start + 1)),
                }
            )
            episode_start = None
            episode_end = None

        records.append(
            {
                "port": row.get("port"),
                "step": int(step),
                "score": float(score),
                "alert_state": int(alert_state),
                "alert_enter": int(enter_evt),
                "alert_exit": int(exit_evt),
                "enter_votes": int(enter_votes),
                "vote_len": int(vote_len),
                "clear_streak": int(clear_streak),
                "gate_horizon_sec": int(gate_horizon),
            }
        )

    # If alert is still active at the end, close episode at last step.
    if episode_start is not None and records:
        last_step = int(records[-1]["step"])
        episodes.append(
            {
                "start_step": int(episode_start),
                "end_step": int(last_step),
                "duration_polls": int(max(1, last_step - episode_start + 1)),
            }
        )

    flap_gap_polls = max(1, int(flap_gap_sec / float(poll_interval_sec)))
    flap_count = 0
    for i in range(1, len(episodes)):
        gap = episodes[i]["start_step"] - episodes[i - 1]["end_step"]
        if gap <= flap_gap_polls:
            flap_count += 1

    return pd.DataFrame(records), episodes, int(flap_count)


def _extract_events(df_port, signal_type, required_persist_steps):
    target_state = "oversubscribed" if signal_type == "oversub" else "slow_drain"
    rows = df_port.sort_values("step").to_dict("records")

    events = []
    run_start = None
    run_end = None
    run_len = 0

    for row in rows:
        step = _to_int(row.get("step"), 0)
        cond = row.get("state") == target_state
        if cond:
            if run_len == 0:
                run_start = step
            run_end = step
            run_len += 1
        else:
            if run_len >= required_persist_steps:
                events.append({"start_step": int(run_start), "end_step": int(run_end)})
            run_start = None
            run_end = None
            run_len = 0

    if run_len >= required_persist_steps:
        events.append({"start_step": int(run_start), "end_step": int(run_end)})

    return events


def evaluate_alert_system(
    df_eval,
    score_col,
    threshold,
    horizon_sec,
    signal_type,
    poll_interval_sec=DEFAULT_POLL_INTERVAL_SEC,
    required_persist_steps=3,
    alert_profile=None,
    flap_gap_sec=DEFAULT_FLAP_GAP_SEC,
):
    """
    Replay alert gating over validation samples and compute event-level metrics.
    """
    needed = ["port", "step", "state", score_col]
    missing = [c for c in needed if c not in df_eval.columns]
    if missing:
        raise ValueError("evaluate_alert_system missing columns: {}".format(missing))

    horizon_steps = max(1, int(int(horizon_sec) / float(poll_interval_sec)))
    by_port = {}
    events_by_port = {}
    episodes_all = []
    flap_total = 0
    alert_enters = []
    alert_counts_by_port = {}
    total_polls = 0
    max_port_polls = 0

    for port, df_port in df_eval.groupby("port"):
        timeline, episodes, flap_count = _simulate_port_alerts(
            df_port=df_port,
            score_col=score_col,
            threshold=float(threshold),
            horizon_sec=int(horizon_sec),
            signal_type=signal_type,
            alert_profile=alert_profile,
            flap_gap_sec=flap_gap_sec,
            poll_interval_sec=poll_interval_sec,
        )
        by_port[port] = timeline
        events = _extract_events(df_port, signal_type, required_persist_steps=required_persist_steps)
        events_by_port[port] = events
        flap_total += int(flap_count)

        for e in episodes:
            item = dict(e)
            item["port"] = port
            episodes_all.append(item)

        enters = timeline[timeline["alert_enter"] == 1]
        alert_counts_by_port[port] = int(len(enters))
        if len(enters):
            for step in enters["step"].tolist():
                alert_enters.append({"port": port, "step": int(step)})

        polls = int(len(timeline))
        total_polls += polls
        if polls > max_port_polls:
            max_port_polls = polls

    events = []
    for port, port_events in events_by_port.items():
        for e in port_events:
            item = dict(e)
            item["port"] = port
            events.append(item)

    caught = 0
    missed = 0
    lead_times_sec = []

    for ev in events:
        port = ev["port"]
        start_step = int(ev["start_step"])
        timeline = by_port.get(port)
        if timeline is None or timeline.empty:
            missed += 1
            continue

        lead_start = start_step - horizon_steps
        window_df = timeline[(timeline["step"] >= lead_start) & (timeline["step"] <= start_step)]
        active_df = window_df[window_df["alert_state"] == 1]
        if active_df.empty:
            missed += 1
            continue

        caught += 1
        first_alert_step = int(active_df["step"].min())
        lead_times_sec.append(int(max(0, (start_step - first_alert_step) * poll_interval_sec)))

    false_alert_count = 0
    late_alert_count = 0
    true_ahead_alert_count = 0
    for ae in alert_enters:
        port = ae["port"]
        step = int(ae["step"])
        port_events = events_by_port.get(port, [])

        upcoming = [
            e for e in port_events
            if (int(e["start_step"]) > step and int(e["start_step"]) <= (step + horizon_steps))
        ]
        if upcoming:
            true_ahead_alert_count += 1
            continue

        active_now = [
            e for e in port_events
            if int(e["start_step"]) <= step <= int(e["end_step"])
        ]
        if active_now:
            late_alert_count += 1
            continue

        false_alert_count += 1

    total_alert_enters = int(len(alert_enters))
    event_total = int(len(events))
    event_recall = float(caught) / float(event_total) if event_total > 0 else 0.0

    total_port_hours = (float(total_polls) * float(poll_interval_sec)) / 3600.0 if total_polls > 0 else 0.0
    switch_hours = (float(max_port_polls) * float(poll_interval_sec)) / 3600.0 if max_port_polls > 0 else 0.0
    alerts_per_port_hour = (float(total_alert_enters) / total_port_hours) if total_port_hours > 0 else 0.0
    alerts_per_switch_hour = (float(total_alert_enters) / switch_hours) if switch_hours > 0 else 0.0

    episode_durations_sec = [
        float(ep["duration_polls"]) * float(poll_interval_sec) for ep in episodes_all
    ]
    avg_episode_sec = _mean(episode_durations_sec)
    p50_episode_sec = _percentile(episode_durations_sec, 50.0)
    p90_episode_sec = _percentile(episode_durations_sec, 90.0)

    port_rates = []
    for port, count in alert_counts_by_port.items():
        polls = len(by_port[port]) if port in by_port else 0
        port_hours = (float(polls) * float(poll_interval_sec)) / 3600.0 if polls > 0 else 0.0
        rate = float(count) / port_hours if port_hours > 0 else 0.0
        port_rates.append({"port": port, "alert_enters": int(count), "alerts_per_port_hour": float(rate)})
    port_rates.sort(key=lambda x: x["alerts_per_port_hour"], reverse=True)

    false_alert_ratio = (
        float(false_alert_count) / float(total_alert_enters) if total_alert_enters > 0 else 0.0
    )

    out = {
        "signal_type": signal_type,
        "horizon_sec": int(horizon_sec),
        "threshold": float(threshold),
        "event_total": event_total,
        "event_caught": int(caught),
        "event_missed": int(missed),
        "event_recall": float(event_recall),
        "lead_time_sec": {
            "p50": float(_percentile(lead_times_sec, 50.0)),
            "p90": float(_percentile(lead_times_sec, 90.0)),
            "mean": float(_mean(lead_times_sec)),
        },
        "alerts": {
            "enter_total": int(total_alert_enters),
            "per_port_hour": float(alerts_per_port_hour),
            "per_switch_hour": float(alerts_per_switch_hour),
            "false_enter_total": int(false_alert_count),
            "late_enter_total": int(late_alert_count),
            "true_ahead_enter_total": int(true_ahead_alert_count),
            "false_enter_ratio": float(false_alert_ratio),
        },
        "episodes": {
            "count": int(len(episodes_all)),
            "avg_duration_sec": float(avg_episode_sec),
            "p50_duration_sec": float(p50_episode_sec),
            "p90_duration_sec": float(p90_episode_sec),
            "flap_count": int(flap_total),
        },
        "top_talker_ports": port_rates[:5],
    }
    return out

