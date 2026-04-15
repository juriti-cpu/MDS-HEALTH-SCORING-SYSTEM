#!/usr/bin/env python3
"""
label_system_health.py
──────────────────────
Fixes applied:
  1) Auto-calibration is PER-HOST (not pooled across fleet)
  2) Memory "decline" uses delta over ~30m (robust, correct sign)
  3) CPU slope is %/min over last 10m with a realistic default threshold (host-relative)
  4) "Sustained high CPU" is host-relative (p95 or mean+2*std) instead of hardcoded 80%
  5) If headroom is near-constant for a host, headroom weight is zeroed and weights renormalized
  6) Rolling feature bug fix: cpu_slope window uses continue not break
  7) mem_free_delta_30m_kb: correct closest-point search (continue not break)
  8) int() cast applied to per-host hdr values in write_calibration_to_config

Output: <input>_labeled.csv (original cols + new cols + labels)

Usage:
  python3 label_system_health.py --csv /tmp/ml_features.csv
  python3 label_system_health.py --csv /tmp/ml_features.csv --auto-calibrate
  python3 label_system_health.py --csv /tmp/ml_features.csv --auto-calibrate --write-config
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def _float_or_none(v):
    if v in (None, '', 'None', 'nan', 'NaN'):
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def _score_lower_is_better(value, ok_below, critical_above):
    """1.0 when value <= ok_below, 0.0 when value >= critical_above, linear between."""
    if value is None:
        return 1.0
    if critical_above == ok_below:
        return 0.0 if value >= critical_above else 1.0
    return _clamp((critical_above - value) / (critical_above - ok_below))


def _score_higher_is_better(value, ok_above, critical_below):
    """1.0 when value >= ok_above, 0.0 when value <= critical_below, linear between."""
    if value is None:
        return 1.0
    if ok_above == critical_below:
        return 1.0 if value >= ok_above else 0.0
    return _clamp((value - critical_below) / (ok_above - critical_below))


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * pct / 100.0
    f = int(k)
    c = f + 1
    if c >= len(sorted_vals):
        return sorted_vals[-1]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _parse_ts(ts_str):
    """Parse ISO timestamp; strip timezone for comparison."""
    if not ts_str:
        return None
    ts_str = ts_str.strip()
    if '+' in ts_str:
        ts_str = ts_str[:ts_str.index('+')]
    try:
        return datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%S.%f")
    except ValueError:
        try:
            return datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None


def _mean_std(vals):
    """Return (mean, std) for a list of floats. std=0 if len < 2."""
    if not vals:
        return 0.0, 0.0
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / n
    return m, var ** 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Load config thresholds
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "exported_models", "switch_health_score_config.json"
)


def load_thresholds(config_path):
    """Return sub-component thresholds + weights from config JSON."""
    with open(config_path) as f:
        cfg = json.load(f)
    sr = cfg["components"]["system_resources"]
    subs = sr["sub_components"]

    return {
        "cpu": {
            "ok":   subs["cpu_score"]["thresholds"]["ok_below_pct"],
            "crit": subs["cpu_score"]["thresholds"]["critical_above_pct"],
            "w":    subs["cpu_score"]["weight"],
        },
        "mem": {
            "ok":   subs["mem_score"]["thresholds"]["ok_below_pct"],
            "crit": subs["mem_score"]["thresholds"]["critical_above_pct"],
            "w":    subs["mem_score"]["weight"],
        },
        "headroom": {
            "ok":   subs["headroom_score"]["thresholds"]["ok_above_bytes"],
            "crit": subs["headroom_score"]["thresholds"]["critical_below_bytes"],
            "w":    subs["headroom_score"]["weight"],
        },
        "fault": {
            "penalty": subs["fault_score"]["thresholds"].get("penalty_per_fault", 0.25),
            "w":       subs["fault_score"]["weight"],
        },
        "alert": cfg.get("alert_thresholds", {}),
        "sys_weight": sr["weight"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Per-host calibration + baselines
# ─────────────────────────────────────────────────────────────────────────────

def auto_calibrate_per_host(rows):
    """
    Derive ok/critical thresholds PER HOST.

    Strategy per host:
      cpu/mem ok  = p95
      cpu/mem crit = p99.5 capped at 95
      headroom ok = p5 (higher is better)
      headroom crit = p1
    """
    by_host = defaultdict(list)
    for r in rows:
        by_host[r["host"]].append(r)

    MIN_PCT_GAP = 15.0
    MIN_HDR_GAP = 20000000  # ~20MB

    cal_by_host = {}

    for host, hrs in by_host.items():
        cpu_vals = sorted(v for v in (_float_or_none(r.get("mds_cpu_total_used_pct")) for r in hrs) if v is not None)
        mem_vals = sorted(v for v in (_float_or_none(r.get("mds_mem_used_pct")) for r in hrs) if v is not None)
        hdr_vals = sorted(v for v in (_float_or_none(r.get("mds_proc_mem_headroom_min")) for r in hrs) if v is not None)

        raw_cpu_ok   = round(_percentile(cpu_vals, 95), 2)
        raw_cpu_crit = min(round(_percentile(cpu_vals, 99.5), 2), 95.0)
        if raw_cpu_crit - raw_cpu_ok < MIN_PCT_GAP:
            raw_cpu_crit = min(raw_cpu_ok + MIN_PCT_GAP, 95.0)

        raw_mem_ok   = round(_percentile(mem_vals, 95), 2)
        raw_mem_crit = min(round(_percentile(mem_vals, 99.5), 2), 95.0)
        if raw_mem_crit - raw_mem_ok < MIN_PCT_GAP:
            raw_mem_crit = min(raw_mem_ok + MIN_PCT_GAP, 95.0)

        raw_hdr_ok   = int(_percentile(hdr_vals, 5))  if hdr_vals else 0
        raw_hdr_crit = int(_percentile(hdr_vals, 1))  if hdr_vals else 0
        if raw_hdr_ok - raw_hdr_crit < MIN_HDR_GAP:
            raw_hdr_crit = max(raw_hdr_ok - MIN_HDR_GAP, 0)

        cal_by_host[host] = {
            "cpu_ok":   raw_cpu_ok,
            "cpu_crit": raw_cpu_crit,
            "mem_ok":   raw_mem_ok,
            "mem_crit": raw_mem_crit,
            "hdr_ok":   raw_hdr_ok,
            "hdr_crit": raw_hdr_crit,
            "n_rows":   len(hrs),
        }

    print("\n[auto-calibrate] Per-host derived thresholds:", file=sys.stderr)
    for host in sorted(cal_by_host.keys()):
        c = cal_by_host[host]
        print("  {} cpu ok<{:.2f}% crit>{:.2f}% | mem ok<{:.2f}% crit>{:.2f}% | hdr ok>{:,} crit<{:,}".format(
            host, c["cpu_ok"], c["cpu_crit"], c["mem_ok"], c["mem_crit"],
            c["hdr_ok"], c["hdr_crit"]
        ), file=sys.stderr)

    return cal_by_host


def compute_per_host_baselines(rows):
    """Per-host mean/std/p75 + anomaly thresholds; also returns fleet mem p75."""
    by_host = defaultdict(list)
    for r in rows:
        by_host[r["host"]].append(r)

    baselines = {}
    for host, hrs in by_host.items():
        cpu_vals = sorted(v for v in (_float_or_none(r.get("mds_cpu_total_used_pct")) for r in hrs) if v is not None)
        mem_vals = sorted(v for v in (_float_or_none(r.get("mds_mem_used_pct"))        for r in hrs) if v is not None)
        hdr_vals = sorted(v for v in (_float_or_none(r.get("mds_proc_mem_headroom_min")) for r in hrs) if v is not None)

        cpu_mean, cpu_std = _mean_std(cpu_vals)
        mem_mean, mem_std = _mean_std(mem_vals)

        cpu_anom = max(cpu_mean + 2.0 * cpu_std, cpu_mean + 5.0)
        mem_anom = max(mem_mean + 2.0 * mem_std, mem_mean + 2.0)

        hdr_p1  = int(_percentile(hdr_vals, 1))  if hdr_vals else 0
        hdr_p99 = int(_percentile(hdr_vals, 99)) if hdr_vals else 0
        hdr_range = hdr_p99 - hdr_p1

        baselines[host] = {
            "cpu_mean":              round(cpu_mean, 2),
            "cpu_std":               round(cpu_std,  2),
            "cpu_anomaly_threshold": round(cpu_anom, 2),
            "mem_mean":              round(mem_mean, 2),
            "mem_std":               round(mem_std,  2),
            "mem_anomaly_threshold": round(mem_anom, 2),
            "cpu_p75":               round(_percentile(cpu_vals, 75), 2),
            "cpu_p95":               round(_percentile(cpu_vals, 95), 2),
            "mem_p75":               round(_percentile(mem_vals, 75), 2),
            "mem_p95":               round(_percentile(mem_vals, 95), 2),
            "hdr_range_p99_p1":      int(hdr_range),
        }

    all_mem = sorted(v for v in (_float_or_none(r.get("mds_mem_used_pct")) for r in rows) if v is not None)
    fleet_mem_p75 = round(_percentile(all_mem, 75), 2) if all_mem else None

    print("\n[baselines] Per-host baselines:", file=sys.stderr)
    for host, b in sorted(baselines.items()):
        print("  {} cpu mean={:.2f} std={:.2f} anom>{:.2f} | mem mean={:.2f} std={:.2f} anom>{:.2f} | hdr_range(p99-p1)={}".format(
            host, b["cpu_mean"], b["cpu_std"], b["cpu_anomaly_threshold"],
            b["mem_mean"], b["mem_std"], b["mem_anomaly_threshold"],
            b["hdr_range_p99_p1"]
        ), file=sys.stderr)
    print("  fleet mem p75={}".format(fleet_mem_p75), file=sys.stderr)

    return baselines, fleet_mem_p75


# ─────────────────────────────────────────────────────────────────────────────
# Rolling-window derived features
# FIX: cpu slope window and mem_free closest-point search both use
#      'continue' (skip out-of-window points) not 'break' (stop early)
# ─────────────────────────────────────────────────────────────────────────────

def recompute_rolling_features(rows):
    """
    Adds per-row:
      cpu_slope_10m           – %/min over last 10m (positive = rising)
      cpu_delta_1poll         – % change vs previous poll
      mem_free_delta_30m_kb   – KB change over ~30m (negative = declining)
      mds_cpu_sustained_high_10m_recomputed – placeholder; filled in score_rows()
    """
    by_host = defaultdict(list)
    for i, r in enumerate(rows):
        ts = _parse_ts(r.get("ts"))
        if ts:
            by_host[r["host"]].append((ts, i))

    for host, entries in by_host.items():
        entries.sort(key=lambda x: x[0])

        for j, (ts, idx) in enumerate(entries):

            # ── cpu_delta_1poll ───────────────────────────────────────────
            if j > 0:
                _, prev_idx = entries[j - 1]
                prev_cpu = _float_or_none(rows[prev_idx].get("mds_cpu_total_used_pct"))
                cur_cpu  = _float_or_none(rows[idx].get("mds_cpu_total_used_pct"))
                rows[idx]["cpu_delta_1poll"] = (
                    round(cur_cpu - prev_cpu, 2)
                    if (prev_cpu is not None and cur_cpu is not None) else None
                )
                # ── cpu_kernel_delta_1poll (Sheet1 R40: kernel CPU spikes) ─
                prev_kern = _float_or_none(rows[prev_idx].get("mds_cpu_kernel_pct"))
                cur_kern  = _float_or_none(rows[idx].get("mds_cpu_kernel_pct"))
                rows[idx]["cpu_kernel_delta_1poll"] = (
                    round(cur_kern - prev_kern, 2)
                    if (prev_kern is not None and cur_kern is not None) else None
                )
            else:
                rows[idx]["cpu_delta_1poll"] = None
                rows[idx]["cpu_kernel_delta_1poll"] = None

            # ── cpu_slope_10m (%/min) ─────────────────────────────────────
            # Backward scan over time-sorted data => once t_k < cutoff, BREAK.
            cutoff_10m = ts - timedelta(minutes=10)
            pts = []
            for k in range(j, -1, -1):
                t_k, idx_k = entries[k]
                if t_k < cutoff_10m:
                    break
                cpu_k = _float_or_none(rows[idx_k].get("mds_cpu_total_used_pct"))
                if cpu_k is not None:
                    x = (t_k - cutoff_10m).total_seconds() / 60.0  # 0..10
                    pts.append((x, cpu_k))

            if len(pts) >= 3:
                n   = len(pts)
                sx  = sum(p[0] for p in pts)
                sy  = sum(p[1] for p in pts)
                sxy = sum(p[0] * p[1] for p in pts)
                sxx = sum(p[0] * p[0] for p in pts)
                denom = n * sxx - sx * sx
                slope = ((n * sxy - sx * sy) / denom) if denom != 0 else 0.0
                rows[idx]["cpu_slope_10m"] = round(slope, 3)
            else:
                rows[idx]["cpu_slope_10m"] = None

            # ── mem_free_delta_30m_kb (closest point near target) ──────────
            target = ts - timedelta(minutes=30)
            tol = timedelta(minutes=10)

            best = None
            best_abs = None

            for k in range(j, -1, -1):
                t_k, idx_k = entries[k]

                # too old to be within tolerance => stop (earlier are even older)
                if t_k < (target - tol):
                    break

                # too new (after target+tol) => keep scanning older points
                if t_k > (target + tol):
                    continue

                free_kb = _float_or_none(rows[idx_k].get("mds_mem_free_kb"))
                if free_kb is None:
                    continue

                abs_dt = abs((t_k - target).total_seconds())
                if best is None or abs_dt < best_abs:
                    best = (t_k, free_kb)
                    best_abs = abs_dt

            free_now = _float_or_none(rows[idx].get("mds_mem_free_kb"))
            if best is not None and free_now is not None:
                rows[idx]["mem_free_delta_30m_kb"] = round(free_now - best[1], 2)
            else:
                rows[idx]["mem_free_delta_30m_kb"] = None

            rows[idx]["mds_cpu_sustained_high_10m_recomputed"] = None

# ─────────────────────────────────────────────────────────────────────────────
# Weight handling
# ─────────────────────────────────────────────────────────────────────────────

def _renormalize_weights(w_cpu, w_mem, w_hdr, w_flt):
    s = w_cpu + w_mem + w_hdr + w_flt
    if s <= 0:
        return 0.0, 0.0, 0.0, 0.0
    return w_cpu / s, w_mem / s, w_hdr / s, w_flt / s


# ─────────────────────────────────────────────────────────────────────────────
# Score each row
# ─────────────────────────────────────────────────────────────────────────────

def score_rows(rows, thresholds, cal_by_host=None, baselines=None, fleet_mem_p75=None):
    penalty    = thresholds["fault"]["penalty"]
    base_w_cpu = thresholds["cpu"]["w"]
    base_w_mem = thresholds["mem"]["w"]
    base_w_hdr = thresholds["headroom"]["w"]
    base_w_flt = thresholds["fault"]["w"]

    warn_ge = thresholds["alert"].get("switch_health_warning",  0.80)
    crit_lt = thresholds["alert"].get("switch_health_critical", 0.40)

    # NOTE: rows list must NOT be reordered after this index is built
    # NOTE: rows list must NOT be reordered after this index is built
    idx_by_host = defaultdict(list)
    for i, r in enumerate(rows):
        ts = _parse_ts(r.get("ts"))
        if ts:
            idx_by_host[r["host"]].append((ts, i))
    for host in idx_by_host:
        idx_by_host[host].sort(key=lambda x: x[0])

    # Map row-index -> position within its host timeline (prevents counting future samples)
    pos_by_row = {}
    for host, entries in idx_by_host.items():
        for pos, (_ts, row_i) in enumerate(entries):
            pos_by_row[row_i] = pos

    for row_i,r in enumerate(rows):
        host = r.get("host")

        # ── thresholds ────────────────────────────────────────────────────
        if cal_by_host is not None and host in cal_by_host:
            cal = cal_by_host[host]
            cpu_ok,  cpu_crit  = cal["cpu_ok"],  cal["cpu_crit"]
            mem_ok,  mem_crit  = cal["mem_ok"],  cal["mem_crit"]
            hdr_ok,  hdr_crit  = cal["hdr_ok"],  cal["hdr_crit"]
        else:
            cpu_ok,  cpu_crit  = thresholds["cpu"]["ok"],      thresholds["cpu"]["crit"]
            mem_ok,  mem_crit  = thresholds["mem"]["ok"],      thresholds["mem"]["crit"]
            hdr_ok,  hdr_crit  = thresholds["headroom"]["ok"], thresholds["headroom"]["crit"]

        # ── dynamic weights ───────────────────────────────────────────────
        host_b    = (baselines or {}).get(host, {})
        hdr_range = host_b.get("hdr_range_p99_p1", None)
        w_cpu, w_mem, w_hdr, w_flt = base_w_cpu, base_w_mem, base_w_hdr, base_w_flt
        if hdr_range is not None and hdr_range < 1024 * 1024:   # < 1 MB variability
            w_hdr = 0.0
        w_cpu, w_mem, w_hdr, w_flt = _renormalize_weights(w_cpu, w_mem, w_hdr, w_flt)

        # ── raw values ────────────────────────────────────────────────────
        cpu_pct  = _float_or_none(r.get("mds_cpu_total_used_pct"))
        mem_pct  = _float_or_none(r.get("mds_mem_used_pct"))
        headroom = _float_or_none(r.get("mds_proc_mem_headroom_min"))
        faults   = _float_or_none(r.get("mds_proc_faults_24h")) or 0.0

        # ── component scores ──────────────────────────────────────────────
        r["cpu_score"]      = round(_score_lower_is_better(cpu_pct,  cpu_ok,  cpu_crit),  4)
        r["mem_score"]      = round(_score_lower_is_better(mem_pct,  mem_ok,  mem_crit),  4)
        r["headroom_score"] = round(_score_higher_is_better(headroom, hdr_ok, hdr_crit),  4)
        r["fault_score"]    = round(_clamp(1.0 - faults * penalty),                       4)

        composite = (
            r["cpu_score"]      * w_cpu +
            r["mem_score"]      * w_mem +
            r["headroom_score"] * w_hdr +
            r["fault_score"]    * w_flt
        )
        r["system_resources_score"] = round(composite, 4)

        if composite >= warn_ge:
            r["health_band"] = "Healthy"
        elif composite >= crit_lt:
            r["health_band"] = "Warning"
        else:
            r["health_band"] = "Critical"

        # ── fleet-threshold binary labels ─────────────────────────────────
        cpu_alarm = (cpu_ok + cpu_crit) / 2.0
        mem_alarm = (mem_ok + mem_crit) / 2.0
        hdr_alarm = (hdr_ok + hdr_crit) / 2.0

        r["label_cpu_stressed"]   = 1 if (cpu_pct  is not None and cpu_pct  > cpu_alarm) else 0
        r["label_mem_pressure"]   = 1 if (mem_pct  is not None and mem_pct  > mem_alarm) else 0
        r["label_headroom_low"]   = 1 if (headroom is not None and headroom < hdr_alarm) else 0
        r["label_has_faults"]     = 1 if faults > 0 else 0
        r["label_unhealthy"]      = 1 if composite < warn_ge else 0
        r["label_critical"]       = 1 if composite < crit_lt else 0

        # ── per-host anomaly labels ───────────────────────────────────────
        cpu_anom_thr = host_b.get("cpu_anomaly_threshold")
        mem_anom_thr = host_b.get("mem_anomaly_threshold")

        r["label_cpu_above_host_norm"] = 1 if (cpu_pct is not None and cpu_anom_thr is not None and cpu_pct > cpu_anom_thr) else 0
        r["label_mem_above_host_norm"] = 1 if (mem_pct is not None and mem_anom_thr is not None and mem_pct > mem_anom_thr) else 0

        # ── CPU trend / spike labels ──────────────────────────────────────
        cpu_slope    = _float_or_none(r.get("cpu_slope_10m"))
        host_cpu_std = host_b.get("cpu_std", 0.0) or 0.0
        slope_thr    = max(1.0, host_cpu_std / 5.0)
        r["label_cpu_trending_up"] = 1 if (cpu_slope is not None and cpu_slope > slope_thr) else 0

        cpu_delta = _float_or_none(r.get("cpu_delta_1poll"))
        r["label_cpu_spike"] = 1 if (cpu_delta is not None and cpu_delta > 20.0) else 0

        # ── fleet mem comparator ──────────────────────────────────────────
        r["label_mem_above_fleet_p75"] = 1 if (
            mem_pct is not None and fleet_mem_p75 is not None and mem_pct > fleet_mem_p75
        ) else 0

        # ── memory decline label ──────────────────────────────────────────
        mem_delta_30m = _float_or_none(r.get("mem_free_delta_30m_kb"))
        r["label_mem_declining"] = 1 if (mem_delta_30m is not None and mem_delta_30m < -20000.0) else 0

         # ── sustained high CPU (host-relative, no future leakage) ─────────
        ts = _parse_ts(r.get("ts"))
        if ts and host in idx_by_host and cpu_pct is not None and row_i in pos_by_row:
            if host_b:
                high_thr = max(
                    host_b.get("cpu_p95", 0.0),
                    host_b.get("cpu_mean", 0.0) + 2.0 * (host_b.get("cpu_std", 0.0) or 0.0),
                )
            else:
                high_thr = 80.0

            cutoff_10m = ts - timedelta(minutes=10)
            count_high = 0

            entries = idx_by_host[host]
            cur_pos = pos_by_row[row_i]   # position of *this row* in host timeline

            # Scan backwards only up to this row’s position (prevents counting future samples)
            for k in range(cur_pos, -1, -1):
                t_k, idx_k = entries[k]
                if t_k < cutoff_10m:
                    break
                c = _float_or_none(rows[idx_k].get("mds_cpu_total_used_pct"))
                if c is not None and c > high_thr:
                    count_high += 1

            r["mds_cpu_sustained_high_10m_recomputed"] = count_high
            r["mds_cpu_sustained_high_10m_final"] = count_high
        else:
            sustained = _float_or_none(r.get("mds_cpu_sustained_high_10m"))
            r["mds_cpu_sustained_high_10m_final"] = sustained or 0
# ─────────────────────────────────────────────────────────────────────────────
# Optional: write calibration back to config
# FIX: int() cast applied to per-host hdr values (median() can return float)
# ─────────────────────────────────────────────────────────────────────────────

def write_calibration_to_config(config_path, cal_by_host):
    if not cal_by_host:
        return

    def median(vals):
        if not vals:
            return 0.0
        s   = sorted(vals)
        n   = len(s)
        mid = n // 2
        return s[mid] if (n % 2 == 1) else (s[mid - 1] + s[mid]) / 2.0

    # FIX: cast all hdr values to int consistently
    per_host_clean = {
        host: {
            "cpu_ok":   c["cpu_ok"],
            "cpu_crit": c["cpu_crit"],
            "mem_ok":   c["mem_ok"],
            "mem_crit": c["mem_crit"],
            "hdr_ok":   int(c["hdr_ok"]),
            "hdr_crit": int(c["hdr_crit"]),
            "n_rows":   c["n_rows"],
        }
        for host, c in cal_by_host.items()
    }

    fleet_cal = {
        "cpu_ok":   round(median([c["cpu_ok"]   for c in cal_by_host.values()]), 2),
        "cpu_crit": round(median([c["cpu_crit"] for c in cal_by_host.values()]), 2),
        "mem_ok":   round(median([c["mem_ok"]   for c in cal_by_host.values()]), 2),
        "mem_crit": round(median([c["mem_crit"] for c in cal_by_host.values()]), 2),
        "hdr_ok":   int(median([c["hdr_ok"]   for c in cal_by_host.values()])),
        "hdr_crit": int(median([c["hdr_crit"] for c in cal_by_host.values()])),
        "basis":    "median_of_per_host_auto_calibration",
        "n_hosts":  len(cal_by_host),
        "hosts":    sorted(cal_by_host.keys()),
        "per_host": per_host_clean,
    }

    with open(config_path) as f:
        cfg = json.load(f)

    sr   = cfg["components"]["system_resources"]
    subs = sr["sub_components"]

    subs["cpu_score"]["thresholds"]["ok_below_pct"]          = fleet_cal["cpu_ok"]
    subs["cpu_score"]["thresholds"]["critical_above_pct"]    = fleet_cal["cpu_crit"]
    subs["mem_score"]["thresholds"]["ok_below_pct"]          = fleet_cal["mem_ok"]
    subs["mem_score"]["thresholds"]["critical_above_pct"]    = fleet_cal["mem_crit"]
    subs["headroom_score"]["thresholds"]["ok_above_bytes"]   = fleet_cal["hdr_ok"]
    subs["headroom_score"]["thresholds"]["critical_below_bytes"] = fleet_cal["hdr_crit"]

    sr["calibration_status"] = "calibrated_from_per_host_medians"
    sr["calibrated_at"]      = datetime.utcnow().isoformat() + "+00:00"
    sr["calibration_basis"]  = fleet_cal

    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2)

    print("[write-config] Updated {} with median-of-host calibration".format(config_path),
          file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(rows):
    print("\n" + "=" * 72)
    print("LABELING SUMMARY")
    print("=" * 72)

    hosts = sorted(set(r["host"] for r in rows))
    for host in hosts:
        hr     = [r for r in rows if r["host"] == host]
        scores = [float(r["system_resources_score"]) for r in hr if r.get("system_resources_score") is not None]
        bands  = defaultdict(int)
        for rr in hr:
            bands[rr.get("health_band", "NA")] += 1
        if scores:
            print("\n  Host: {}  ({} rows)".format(host, len(hr)))
            print("    score  min={:.4f}  max={:.4f}  mean={:.4f}".format(
                min(scores), max(scores), sum(scores) / len(scores)))
            for b in ("Healthy", "Warning", "Critical"):
                pct = bands[b] / len(hr) * 100 if hr else 0
                print("    {:10s} {:5d} rows  ({:5.1f}%)".format(b, bands[b], pct))

    print("\n  Overall ({} rows):".format(len(rows)))
    all_bands = defaultdict(int)
    for r in rows:
        all_bands[r.get("health_band", "NA")] += 1
    for b in ("Healthy", "Warning", "Critical"):
        pct = all_bands[b] / len(rows) * 100 if rows else 0
        print("    {:10s} {:5d} rows  ({:5.1f}%)".format(b, all_bands[b], pct))

    print("\n  Label distribution:")
    labels = (
        "label_cpu_stressed", "label_mem_pressure", "label_headroom_low",
        "label_has_faults", "label_unhealthy", "label_critical",
        "label_mem_declining",
        "label_cpu_above_host_norm", "label_mem_above_host_norm",
        "label_cpu_trending_up", "label_cpu_spike", "label_mem_above_fleet_p75",
    )
    for label in labels:
        ones = sum(1 for r in rows if str(r.get(label)) == "1" or r.get(label) == 1)
        pct  = ones / len(rows) * 100 if rows else 0
        print("    {:35s}  {:5d} positive  ({:5.1f}%)".format(label, ones, pct))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Label system-resource telemetry with health scores and binary labels",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--csv",            required=True, help="Input ml_features.csv path")
    ap.add_argument("--config",         default=_DEFAULT_CONFIG,
                    help="Path to switch_health_score_config.json")
    ap.add_argument("--auto-calibrate", action="store_true",
                    help="Derive thresholds per host from dataset percentiles")
    ap.add_argument("--write-config",   action="store_true",
                    help="Write fleet-median calibration back to config.json")
    ap.add_argument("--out",            default=None,
                    help="Output CSV path (default: <input>_labeled.csv)")
    args = ap.parse_args()

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No rows read from {}".format(args.csv), file=sys.stderr)
        return 2
    print("[label] Read {} rows from {}".format(len(rows), args.csv), file=sys.stderr)

    thresholds = load_thresholds(args.config)

    baselines, fleet_mem_p75 = compute_per_host_baselines(rows)

    print("[label] Recomputing rolling-window features ...", file=sys.stderr)
    recompute_rolling_features(rows)

    cal_by_host = None
    if args.auto_calibrate:
        cal_by_host = auto_calibrate_per_host(rows)
        if args.write_config:
            write_calibration_to_config(args.config, cal_by_host)

    score_rows(rows, thresholds,
               cal_by_host=cal_by_host,
               baselines=baselines,
               fleet_mem_p75=fleet_mem_p75)

    print_summary(rows)

    out_path = args.out or args.csv.replace(".csv", "_labeled.csv")
    fieldnames = list(rows[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n[label] Wrote {} rows to {}".format(len(rows), out_path), file=sys.stderr)
    new_cols = [
        "cpu_score", "mem_score", "headroom_score", "fault_score",
        "system_resources_score", "health_band",
        "label_cpu_stressed", "label_mem_pressure", "label_headroom_low",
        "label_has_faults", "label_unhealthy", "label_critical",
        "label_mem_declining",
        "label_cpu_above_host_norm", "label_mem_above_host_norm",
        "label_cpu_trending_up", "label_cpu_spike", "label_mem_above_fleet_p75",
        "mds_cpu_sustained_high_10m_final", "mds_cpu_sustained_high_10m_recomputed",
        "cpu_slope_10m", "cpu_delta_1poll", "mem_free_delta_30m_kb",
    ]
    print("[label] New columns added:", file=sys.stderr)
    for c in new_cols:
        print("    {}".format(c), file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())