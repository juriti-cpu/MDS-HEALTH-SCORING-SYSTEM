#!/usr/bin/env python3
"""
mds_sysresources_collect.py
────────────────────────────
Collect + parse MDS system-resource metrics (Stage-1, Stage-2, Stage-1.5)
via a single paramiko SSH session.  Password is prompted interactively.

Commands:
  Stage-1.5  (1h)   : show system uptime
  Stage-1    (60s)  : show system resources
  Stage-2a   (300s) : show processes cpu
  Stage-2b   (300s) : show processes memory
  Stage-2c   (900s) : show processes log

Output: JSON to stdout  (and optionally to --out-json file)

Usage:
    python3 mds_sysresources_collect.py --host 10.197.155.114 --user admin
    python3 mds_sysresources_collect.py --host 10.197.155.114 --user admin \
        --out-json /tmp/mds_metrics.json --stage all
    python3 mds_sysresources_collect.py --host 10.197.155.114 --user admin \
        --stage 1          # only show system resources
    python3 mds_sysresources_collect.py --host 10.197.155.114 --user admin \
        --stage 2          # all three show processes ... commands
"""
from __future__ import print_function

import argparse
import getpass
import json
import re
import sys
from datetime import datetime, timezone

# ── paramiko ──────────────────────────────────────────────────────────────────
try:
    import paramiko
except ImportError:
    sys.exit("ERROR: paramiko not installed.  Run: pip install paramiko")


# ─────────────────────────────────────────────────────────────────────────────
# SSH helpers
# ─────────────────────────────────────────────────────────────────────────────

def ssh_connect(host, user, password, port=22, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=host,
        port=port,
        username=user,
        password=password,
        timeout=timeout,
        allow_agent=False,
        look_for_keys=False,
    )
    return client


def ssh_run(client, cmd, timeout=60):
    """Run one NX-OS CLI command; return stdout text."""
    _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="ignore")
    err = stderr.read().decode("utf-8", errors="ignore")
    if err.strip():
        print("  [WARN] stderr for '{}': {}".format(cmd, err.strip()[:200]),
              file=sys.stderr)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Stage-1.5 : show system uptime
# ─────────────────────────────────────────────────────────────────────────────

def parse_system_uptime(text):
    """
    Example:
      System start time:    Tue Feb 10 14:55:16 2026
      System uptime:        12 days, 17 hours, 8 minutes, 34 seconds
    """
    m = {}

    start = re.search(
        r"System start time\s*:\s*(.+)", text, re.I
    )
    if start:
        m["mds_system_start_time"] = start.group(1).strip()

    uptime = re.search(
        r"System uptime\s*:\s*(.+)", text, re.I
    )
    if uptime:
        m["mds_system_uptime"] = uptime.group(1).strip()

    return m


# ─────────────────────────────────────────────────────────────────────────────
# Stage-1 : show system resources
# ─────────────────────────────────────────────────────────────────────────────

def parse_system_resources(text):
    """
    Load average:   1 minute: 0.00   5 minutes: 0.05   15 minutes: 0.05
    Processes   :   329 total, 1 running
    CPU states  :   0.12% user,   0.00% kernel,   99.87% idle
    Memory usage:   5986724K total,   2057712K used,   3929012K free
    """
    m = {}

    # load average
    la = re.search(
        r"Load average\s*:\s*1 minute\s*:\s*([\d.]+)\s+"
        r"5 minutes\s*:\s*([\d.]+)\s+"
        r"15 minutes\s*:\s*([\d.]+)",
        text, re.I
    )
    if la:
        m["mds_load_avg_1m"]  = float(la.group(1))
        m["mds_load_avg_5m"]  = float(la.group(2))
        m["mds_load_avg_15m"] = float(la.group(3))

    # processes
    proc = re.search(
        r"Processes\s*:\s*(\d+)\s+total\s*,\s*(\d+)\s+running",
        text, re.I
    )
    if proc:
        m["mds_processes_total"]   = int(proc.group(1))
        m["mds_processes_running"] = int(proc.group(2))

    # CPU states (aggregate line only; per-CPU lines start with spaces)
    cpu = re.search(
        r"^CPU states\s*:\s*([\d.]+)%\s+user\s*,\s*([\d.]+)%\s+kernel\s*,\s*([\d.]+)%\s+idle",
        text, re.I | re.M
    )
    if cpu:
        m["mds_cpu_user_pct"]   = float(cpu.group(1))
        m["mds_cpu_kernel_pct"] = float(cpu.group(2))
        m["mds_cpu_idle_pct"]   = float(cpu.group(3))
        # derived
        m["mds_cpu_total_used_pct"] = round(
            m["mds_cpu_user_pct"] + m["mds_cpu_kernel_pct"], 4
        )

    # Memory usage
    mem = re.search(
        r"Memory usage\s*:\s*(\d+)K\s+total\s*,\s*(\d+)K\s+used\s*,\s*(\d+)K\s+free",
        text, re.I
    )
    if mem:
        m["mds_mem_total_kb"] = int(mem.group(1))
        m["mds_mem_used_kb"]  = int(mem.group(2))
        m["mds_mem_free_kb"]  = int(mem.group(3))
        # derived
        if m["mds_mem_total_kb"] > 0:
            m["mds_mem_used_pct"] = round(
                m["mds_mem_used_kb"] / m["mds_mem_total_kb"] * 100, 4
            )

    # optional: buffers / cache (not always present)
    buf = re.search(r"(\d+)K\s+buffers", text, re.I)
    m["mds_mem_buffers_kb"] = int(buf.group(1)) if buf else None

    cac = re.search(r"(\d+)K\s+cached?", text, re.I)
    m["mds_mem_cache_kb"] = int(cac.group(1)) if cac else None

    # Note: slope / sustained-high require time-series history; not computable
    # from a single snapshot. Placeholders left null.
    m["mds_cpu_sustained_high_10m"]  = None  # computed by time-series layer
    m["mds_mem_free_slope_30m"]      = None  # computed by time-series layer

    return m


# ─────────────────────────────────────────────────────────────────────────────
# Stage-2a : show processes cpu
# ─────────────────────────────────────────────────────────────────────────────

def parse_processes_cpu(text):
    """
    Actual NX-OS column order (this switch):
      PID  Runtime(ms)  Invoked  uSecs  5Sec  1Min  5Min  TTY  Process  1Sec

    Example row:
      '    1    5730  221795  0   0.00%  0.00%  0.00%  -  init  0.00%'

    The TTY column (-, 0, S0 …) sits between 5Min% and the Process name.
    The real 1Sec column is appended at the far right.
    """
    rows = []
    header_pat = re.compile(r"PID\s+Runtime", re.I)
    # Detect whether header includes "1Sec" at the end
    has_1sec_col = False
    lines = text.splitlines()
    in_table = False
    for line in lines:
        if header_pat.search(line):
            in_table = True
            has_1sec_col = bool(re.search(r"1Sec", line, re.I))
            continue
        if not in_table:
            continue
        if re.match(r"^\s*[-\s]+$", line):
            continue

        # Try format WITH trailing 1Sec column: PID rt inv us 5s 1m 5m TTY proc 1sec
        m = re.match(
            r"^\s*(\d+)\s+"           # PID
            r"(\d+)\s+"               # Runtime(ms)
            r"(\d+)\s+"               # Invoked
            r"(\d+)\s+"               # uSecs
            r"([\d.]+)%\s+"           # 5Sec
            r"([\d.]+)%\s+"           # 1Min
            r"([\d.]+)%\s+"           # 5Min
            r"(\S+)\s+"               # TTY  (-, 0, S0 …)
            r"(\S+)\s+"               # Process name
            r"([\d.]+)%",             # 1Sec (appended column)
            line
        )
        if m:
            pid     = int(m.group(1))
            rt_ms   = int(m.group(2))
            invoked = int(m.group(3))
            usecs   = int(m.group(4))
            pct_5s  = float(m.group(5))
            # group 6 = 1Min, group 7 = 5Min, group 8 = TTY
            process = m.group(9).strip()
            pct_1s  = float(m.group(10))
        else:
            # Fallback: no TTY / no 1Sec column
            m2 = re.match(
                r"^\s*(\d+)\s+"
                r"(\d+)\s+"
                r"(\d+)\s+"
                r"(\d+)\s+"
                r"([\d.]+)%\s+"
                r"([\d.]+)%\s+"
                r"([\d.]+)%\s+"
                r"(\S+)$",
                line
            )
            if not m2:
                continue
            pid     = int(m2.group(1))
            rt_ms   = int(m2.group(2))
            invoked = int(m2.group(3))
            usecs   = int(m2.group(4))
            pct_5s  = float(m2.group(5))
            process = m2.group(8).strip()
            pct_1s  = pct_5s   # best available proxy

        rows.append({
            "pid":                       pid,
            "process":                   process,
            "mds_proc_cpu_1sec_pct":     pct_1s,
            "mds_proc_cpu_5sec_pct":     pct_5s,
            "mds_proc_runtime_ms":       rt_ms,
            "mds_proc_invoked":          invoked,
            "mds_proc_usecs_per_invoke": usecs,
        })

    derived = {}
    if rows:
        derived["mds_top_proc_cpu_1sec_pct"] = max(
            r["mds_proc_cpu_1sec_pct"] for r in rows
        )
    else:
        derived["mds_top_proc_cpu_1sec_pct"] = None

    return rows, derived


# ─────────────────────────────────────────────────────────────────────────────
# Stage-2b : show processes memory
# ─────────────────────────────────────────────────────────────────────────────

_UNLIMITED_MEM_SENTINEL = 4294967295  # 0xFFFFFFFF

def parse_processes_memory(text):
    """
    PID    MemAlloc    MemLimit    MemUsed    StackBase/Ptr   Process
    -----  ----------  ----------  ---------  --------------  -------
    1       2117632    4294967295   1310720   bfff9da0/...    init
    """
    rows = []
    header_pat = re.compile(r"PID\s+MemAlloc", re.I)
    lines = text.splitlines()
    in_table = False
    for line in lines:
        if header_pat.search(line):
            in_table = True
            continue
        if not in_table:
            continue
        if re.match(r"^\s*[-\s]+$", line):
            continue
        # PID MemAlloc MemLimit MemUsed StackBase/Ptr Process
        m = re.match(
            r"^\s*(\d+)\s+"         # PID
            r"(\d+)\s+"             # MemAlloc
            r"(\d+)\s+"             # MemLimit
            r"(\d+)\s+"             # MemUsed
            r"\S+\s+"               # StackBase/Ptr (skip)
            r"(.+)$",               # Process
            line
        )
        if m:
            pid      = int(m.group(1))
            alloc    = int(m.group(2))
            limit    = int(m.group(3))
            used     = int(m.group(4))
            process  = m.group(5).strip()

            # headroom only meaningful when limit is not 0 or sentinel
            if limit > 0 and limit != _UNLIMITED_MEM_SENTINEL:
                headroom = limit - used
            else:
                headroom = None

            rows.append({
                "pid":                  pid,
                "process":              process,
                "mds_proc_mem_alloc":   alloc,
                "mds_proc_mem_limit":   limit if limit != _UNLIMITED_MEM_SENTINEL else None,
                "mds_proc_mem_used":    used,
                "mds_proc_mem_headroom": headroom,
            })

    derived = {}
    if rows:
        derived["mds_top_proc_mem_used"] = max(
            r["mds_proc_mem_used"] for r in rows
        )
        headrooms = [r["mds_proc_mem_headroom"] for r in rows
                     if r["mds_proc_mem_headroom"] is not None]
        derived["mds_proc_mem_headroom_min"] = min(headrooms) if headrooms else None
    else:
        derived["mds_top_proc_mem_used"] = None
        derived["mds_proc_mem_headroom_min"] = None

    return rows, derived


# ─────────────────────────────────────────────────────────────────────────────
# Stage-2c : show processes log
# ─────────────────────────────────────────────────────────────────────────────

_LOG_TS_FMT = "%a %b %d %H:%M:%S %Y"   # "Thu Oct  3 11:16:28 2024"

def _parse_log_ts(raw):
    """Parse NX-OS log timestamp; handles double-space in day field."""
    raw = re.sub(r" {2,}", " ", raw.strip())
    try:
        return datetime.strptime(raw, _LOG_TS_FMT)
    except ValueError:
        return None


def parse_processes_log(text, last_seen_ts=None):
    """
    Process      PID  Normal-exit  Stack  Core  Log-create-time
    -----------  ---  -----------  -----  ----  ---------------
    init          1   Y            N      N     Mon Sep  5 10:01:00 2022

    last_seen_ts: datetime — only emit events newer than this (incremental).
    Returns (all_rows, new_rows, derived)
    """
    rows = []
    header_pat = re.compile(r"Process\s+PID\s+Normal", re.I)
    lines = text.splitlines()
    in_table = False
    for line in lines:
        if header_pat.search(line):
            in_table = True
            continue
        if not in_table:
            continue
        if re.match(r"^\s*[-\s]+$", line):
            continue
        # Process PID Normal-exit Stack Core Log-create-time
        # timestamp has spaces so we match greedily at the end
        m = re.match(
            r"^\s*(\S+)\s+"             # Process
            r"(\d+)\s+"                 # PID
            r"([YN])\s+"                # Normal-exit
            r"([YN])\s+"                # Stack
            r"([YN])\s+"                # Core
            r"(.+)$",                   # Log-create-time (rest of line)
            line
        )
        if m:
            ts_raw = m.group(6).strip()
            ts     = _parse_log_ts(ts_raw)
            rows.append({
                "process":       m.group(1).strip(),
                "pid":           int(m.group(2)),
                "normal_exit":   m.group(3),
                "stack":         m.group(4),
                "core":          m.group(5),
                "log_create_time": ts_raw,
                "log_create_ts": ts.isoformat() if ts else None,
            })

    now = datetime.now()
    cutoff_24h = now.timestamp() - 86400

    faults_24h = 0
    new_rows = []
    for r in rows:
        ts = _parse_log_ts(r["log_create_time"])
        is_fault = (r["normal_exit"] == "N")
        if ts and ts.timestamp() >= cutoff_24h and is_fault:
            faults_24h += 1
        # incremental filter
        if last_seen_ts is None or (ts and ts > last_seen_ts):
            new_rows.append(r)

    # update last_seen_ts to max ts in this batch
    all_ts = [_parse_log_ts(r["log_create_time"]) for r in rows]
    all_ts = [t for t in all_ts if t is not None]
    new_last_seen = max(all_ts).isoformat() if all_ts else None

    derived = {
        "mds_proc_faults_24h": faults_24h,
        "last_seen_log_time":  new_last_seen,
        "new_events_this_poll": len(new_rows),
    }

    return rows, new_rows, derived


# ─────────────────────────────────────────────────────────────────────────────
# Switch Health Score — system_resources component scorer
# ─────────────────────────────────────────────────────────────────────────────

import os as _os

_CONFIG_PATH_DEFAULT = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "exported_models", "switch_health_score_config.json"
)


def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def _load_sys_res_config(config_path=None):
    """Load the system_resources sub-component config from the health-score JSON.

    Returns the full sub-component dict so callers never need to know
    the file structure.  Raises FileNotFoundError / KeyError on problems.
    """
    path = config_path or _CONFIG_PATH_DEFAULT
    with open(path) as f:
        cfg = json.load(f)
    return cfg["components"]["system_resources"]


def _score_piecewise_lower_is_better(value, ok_below, critical_above):
    """Score a metric where *lower* is healthier (e.g. CPU%, mem%).

    Returns 1.0 when value ≤ ok_below, 0.0 when value ≥ critical_above,
    linear in between.
    """
    if value is None:
        return 1.0
    return _clamp((critical_above - value) / (critical_above - ok_below))


def _score_piecewise_higher_is_better(value, ok_above, critical_below):
    """Score a metric where *higher* is healthier (e.g. headroom bytes).

    Returns 1.0 when value ≥ ok_above, 0.0 when value ≤ critical_below,
    linear in between.  None → 1.0 (unconstrained).
    """
    if value is None:
        return 1.0
    return _clamp((value - critical_below) / (ok_above - critical_below))


def score_system_resources(metrics_json: dict,
                           config_path: str = None) -> dict:
    """Compute the system_resources health score (0–1) by reading ALL weights
    and thresholds from switch_health_score_config.json.

    Nothing is hardcoded here — every number comes from the JSON config.

    Parameters
    ----------
    metrics_json : dict
        Parsed output from this collector (with stage_1, stage_2a, … keys).
    config_path : str, optional
        Path to switch_health_score_config.json.  Defaults to
        <script_dir>/exported_models/switch_health_score_config.json.

    Returns
    -------
    dict with system_resources_score, band, sub_scores, inputs_used,
    and config_source for traceability.
    """
    cfg = _load_sys_res_config(config_path)
    subs = cfg["sub_components"]

    # ── read raw metrics from the snapshot ───────────────────────────────
    s1  = metrics_json.get("stage_1",  {})
    s1m = s1.get("metrics", {}) if isinstance(s1, dict) else {}
    s2b = metrics_json.get("stage_2b", {})
    s2b_d = s2b.get("derived", {}) if isinstance(s2b, dict) else {}
    s2c = metrics_json.get("stage_2c", {})
    s2c_d = s2c.get("derived", {}) if isinstance(s2c, dict) else {}

    cpu_pct   = s1m.get("mds_cpu_total_used_pct")
    mem_pct   = s1m.get("mds_mem_used_pct")
    headroom  = s2b_d.get("mds_proc_mem_headroom_min")
    faults    = s2c_d.get("mds_proc_faults_24h", 0) or 0

    # ── compute each sub-score using thresholds from config ──────────────
    sub_scores = {}

    # cpu_score  (lower-is-better)
    cpu_cfg = subs["cpu_score"]["thresholds"]
    sub_scores["cpu_score"] = _score_piecewise_lower_is_better(
        cpu_pct, cpu_cfg["ok_below_pct"], cpu_cfg["critical_above_pct"]
    )

    # mem_score  (lower-is-better)
    mem_cfg = subs["mem_score"]["thresholds"]
    sub_scores["mem_score"] = _score_piecewise_lower_is_better(
        mem_pct, mem_cfg["ok_below_pct"], mem_cfg["critical_above_pct"]
    )

    # headroom_score  (higher-is-better)
    hr_cfg = subs["headroom_score"]["thresholds"]
    sub_scores["headroom_score"] = _score_piecewise_higher_is_better(
        headroom, hr_cfg["ok_above_bytes"], hr_cfg["critical_below_bytes"]
    )

    # fault_score  (count-based — read penalty per fault from config)
    flt_cfg = subs["fault_score"]["thresholds"]
    penalty = flt_cfg.get("penalty_per_fault", 0.25)
    sub_scores["fault_score"] = _clamp(1.0 - faults * penalty)

    # ── composite — weights from config ──────────────────────────────────
    composite = 0.0
    for name, sub_cfg in subs.items():
        w = sub_cfg["weight"]
        composite += sub_scores[name] * w
    composite = round(composite, 4)

    # ── band — thresholds from alert_thresholds in the same config ───────
    # Fall back to sensible hard defaults only if keys are completely absent
    try:
        with open(config_path or _CONFIG_PATH_DEFAULT) as f:
            full_cfg = json.load(f)
        at = full_cfg.get("alert_thresholds", {})
    except Exception:
        at = {}
    healthy_ge  = at.get("switch_health_warning",  0.80)
    critical_lt = at.get("switch_health_critical",  0.40)

    if composite >= healthy_ge:
        band = "Healthy"
    elif composite >= critical_lt:
        band = "Warning"
    else:
        band = "Critical"

    return {
        "system_resources_score": composite,
        "band": band,
        "sub_scores": {k: round(v, 4) for k, v in sub_scores.items()},
        "inputs_used": {
            "mds_cpu_total_used_pct":    cpu_pct,
            "mds_mem_used_pct":          mem_pct,
            "mds_proc_mem_headroom_min": headroom,
            "mds_proc_faults_24h":       faults,
        },
        "config_source": config_path or _CONFIG_PATH_DEFAULT,
        "calibration_status": cfg.get("calibration_status", "uncalibrated"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Calibrate — derive thresholds from live snapshot + write back to config
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_from_snapshot(metrics_json: dict,
                            config_path: str = None,
                            headroom_margin: float = 2.0,
                            cpu_margin: float = 1.5,
                            mem_margin: float = 1.5,
                            write: bool = False) -> dict:
    """Propose (and optionally write) threshold values derived from a live
    snapshot rather than hand-picked magic numbers.

    Strategy
    --------
    * ok threshold   = current value × margin   (still leaves room before trouble)
    * critical threshold = a sensible cap (95 % for pct metrics, etc.)
    * For headroom: critical = current / headroom_margin, ok = current value

    Parameters
    ----------
    headroom_margin, cpu_margin, mem_margin:
        Multipliers that define how far above the current reading the
        "ok" threshold should sit.  e.g. cpu_margin=1.5 and current
        CPU=8.6% → ok_below = 12.9%.
    write : bool
        If True, update the config JSON on disk.

    Returns
    -------
    dict with proposed thresholds and the snapshot values they were derived from.
    """
    path = config_path or _CONFIG_PATH_DEFAULT

    s1m  = metrics_json.get("stage_1",  {}).get("metrics", {})
    s2b_d = metrics_json.get("stage_2b", {}).get("derived", {})
    s2c_d = metrics_json.get("stage_2c", {}).get("derived", {})

    cpu_pct  = s1m.get("mds_cpu_total_used_pct", 0.0)
    mem_pct  = s1m.get("mds_mem_used_pct", 0.0)
    headroom = s2b_d.get("mds_proc_mem_headroom_min")
    faults   = s2c_d.get("mds_proc_faults_24h", 0) or 0

    proposed = {
        "cpu_score": {
            "ok_below_pct":      round(min(cpu_pct * cpu_margin, 80.0), 2),
            "critical_above_pct": 95,
            "basis": "ok = min(current {:.1f}% × {:.1f} margin, 80%), critical = 95% hard cap".format(
                cpu_pct, cpu_margin),
        },
        "mem_score": {
            "ok_below_pct":      round(min(mem_pct * mem_margin, 85.0), 2),
            "critical_above_pct": 95,
            "basis": "ok = min(current {:.1f}% × {:.1f} margin, 85%), critical = 95% hard cap".format(
                mem_pct, mem_margin),
        },
        "headroom_score": {},
        "fault_score": {
            "ok_count": 0,
            "penalty_per_fault": 0.25,
            "basis": "0 faults = perfect; each fault reduces score by 0.25 (caps at 0 after 4 faults)."
        },
        "snapshot_values": {
            "mds_cpu_total_used_pct": cpu_pct,
            "mds_mem_used_pct":       mem_pct,
            "mds_proc_mem_headroom_min": headroom,
            "mds_proc_faults_24h":    faults,
            "collected_at": metrics_json.get("collected_at"),
            "host": metrics_json.get("host"),
        },
    }

    if headroom is not None:
        proposed["headroom_score"] = {
            "ok_above_bytes":      headroom,
            "critical_below_bytes": int(headroom / headroom_margin),
            "basis": "ok = current headroom {}; critical = current / {:.1f} = {}".format(
                headroom, headroom_margin, int(headroom / headroom_margin)),
        }
    else:
        proposed["headroom_score"] = {
            "ok_above_bytes":      524288000,
            "critical_below_bytes": 52428800,
            "basis": "headroom is None (unconstrained) — using conservative defaults.",
        }

    if write:
        with open(path) as f:
            full_cfg = json.load(f)

        sr = full_cfg["components"]["system_resources"]
        sr["sub_components"]["cpu_score"]["thresholds"].update({
            "ok_below_pct":       proposed["cpu_score"]["ok_below_pct"],
            "critical_above_pct": proposed["cpu_score"]["critical_above_pct"],
        })
        sr["sub_components"]["mem_score"]["thresholds"].update({
            "ok_below_pct":       proposed["mem_score"]["ok_below_pct"],
            "critical_above_pct": proposed["mem_score"]["critical_above_pct"],
        })
        sr["sub_components"]["headroom_score"]["thresholds"].update({
            "ok_above_bytes":      proposed["headroom_score"]["ok_above_bytes"],
            "critical_below_bytes": proposed["headroom_score"]["critical_below_bytes"],
        })
        sr["sub_components"]["fault_score"]["thresholds"]["penalty_per_fault"] = \
            proposed["fault_score"]["penalty_per_fault"]

        sr["calibration_status"] = "calibrated_single_snapshot"
        sr["calibrated_at"] = metrics_json.get("collected_at")
        sr["calibrated_from_host"] = metrics_json.get("host")
        sr["calibration_basis"] = proposed

        with open(path, "w") as f:
            json.dump(full_cfg, f, indent=2)
        print("[calibrate] Wrote updated thresholds to {}".format(path),
              file=sys.stderr)

    return proposed


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Collect + parse MDS system resource metrics via SSH"
    )
    ap.add_argument("--host", required=True, help="Switch management IP")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "1", "1.5", "2", "2a", "2b", "2c"],
        help="Which stages to run (default: all)"
    )
    ap.add_argument("--out-json", default=None, help="Write JSON output to this file")
    ap.add_argument(
        "--last-log-ts",
        default=None,
        help="ISO timestamp: only emit process log events newer than this"
    )
    ap.add_argument(
        "--config",
        default=None,
        help="Path to switch_health_score_config.json (default: auto-detect beside this script)"
    )
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="After collecting, derive thresholds from this snapshot and write them into the config JSON"
    )
    args = ap.parse_args()

    # Open /dev/tty directly so password prompt works even when stdout is piped
    try:
        with open("/dev/tty", "r") as tty:
            import termios, tty as tty_mod
            old = termios.tcgetattr(tty)
            try:
                tty_mod.setraw(tty.fileno(), termios.TCSANOW)
                tty.write("Password for {}@{}: ".format(args.user, args.host))
                tty.flush()
                password = ""
                while True:
                    ch = tty.read(1)
                    if ch in ("\n", "\r"):
                        break
                    password += ch
            finally:
                termios.tcsetattr(tty, termios.TCSANOW, old)
        print("", file=sys.stderr)
    except Exception:
        password = getpass.getpass("Password for {}@{}: ".format(args.user, args.host))

    print("Connecting to {}@{} ...".format(args.user, args.host), file=sys.stderr)
    client = ssh_connect(args.host, args.user, password,
                         port=args.port, timeout=args.timeout)
    print("Connected.", file=sys.stderr)

    collected_at = datetime.now(timezone.utc).isoformat()
    result = {
        "collected_at": collected_at,
        "host": args.host,
        "stage_1_5": None,
        "stage_1":   None,
        "stage_2a":  None,
        "stage_2b":  None,
        "stage_2c":  None,
    }

    run_all   = (args.stage == "all")
    run_1_5   = run_all or args.stage == "1.5"
    run_1     = run_all or args.stage == "1"
    run_2     = run_all or args.stage == "2"
    run_2a    = run_2   or args.stage == "2a"
    run_2b    = run_2   or args.stage == "2b"
    run_2c    = run_2   or args.stage == "2c"

    # ── Stage 1.5 ─────────────────────────────────────────────────────────────
    if run_1_5:
        print("Running: show system uptime ...", file=sys.stderr)
        raw = ssh_run(client, "show system uptime", timeout=args.timeout)
        result["stage_1_5"] = {
            "raw": raw,
            "metrics": parse_system_uptime(raw),
        }

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    if run_1:
        print("Running: show system resources ...", file=sys.stderr)
        raw = ssh_run(client, "show system resources", timeout=args.timeout)
        result["stage_1"] = {
            "raw": raw,
            "metrics": parse_system_resources(raw),
        }

    # ── Stage 2a ──────────────────────────────────────────────────────────────
    if run_2a:
        print("Running: show processes cpu ...", file=sys.stderr)
        raw = ssh_run(client, "show processes cpu", timeout=args.timeout)
        rows, derived = parse_processes_cpu(raw)
        result["stage_2a"] = {
            "raw": raw,
            "per_process": rows,
            "derived": derived,
        }

    # ── Stage 2b ──────────────────────────────────────────────────────────────
    if run_2b:
        print("Running: show processes memory ...", file=sys.stderr)
        raw = ssh_run(client, "show processes memory", timeout=args.timeout)
        rows, derived = parse_processes_memory(raw)
        result["stage_2b"] = {
            "raw": raw,
            "per_process": rows,
            "derived": derived,
        }

    # ── Stage 2c ──────────────────────────────────────────────────────────────
    if run_2c:
        print("Running: show processes log ...", file=sys.stderr)
        raw = ssh_run(client, "show processes log", timeout=args.timeout)
        last_ts = None
        if args.last_log_ts:
            try:
                last_ts = datetime.fromisoformat(args.last_log_ts)
            except Exception:
                pass
        all_rows, new_rows, derived = parse_processes_log(raw, last_seen_ts=last_ts)
        result["stage_2c"] = {
            "raw": raw,
            "all_events": all_rows,
            "new_events": new_rows,
            "derived": derived,
        }

    client.close()

    # ── Output ────────────────────────────────────────────────────────────────
    out_json = json.dumps(result, indent=2, default=str)

    if args.out_json:
        with open(args.out_json, "w") as f:
            f.write(out_json)
        print("Saved to {}".format(args.out_json), file=sys.stderr)

    # Pretty summary to stdout
    print("\n" + "=" * 72)
    print("MDS METRICS SNAPSHOT  host={}  at={}".format(args.host, collected_at))
    print("=" * 72)

    if result["stage_1_5"]:
        m = result["stage_1_5"]["metrics"]
        print("\n[Stage 1.5 – System Uptime]")
        for k, v in m.items():
            print("  {:35s} {}".format(k, v))

    if result["stage_1"]:
        m = result["stage_1"]["metrics"]
        print("\n[Stage 1 – System Resources]")
        for k, v in m.items():
            print("  {:35s} {}".format(k, v))

    if result["stage_2a"]:
        d = result["stage_2a"]["derived"]
        rows = result["stage_2a"]["per_process"]
        print("\n[Stage 2a – Processes CPU]  {} processes parsed".format(len(rows)))
        print("  {:35s} {}".format("mds_top_proc_cpu_1sec_pct", d["mds_top_proc_cpu_1sec_pct"]))
        top5 = sorted(rows, key=lambda r: r["mds_proc_cpu_1sec_pct"], reverse=True)[:5]
        print("  Top-5 by cpu_1sec_pct:")
        for r in top5:
            print("    pid={:<6d} {:30s}  cpu={:.2f}%  rt_ms={}  invoked={}".format(
                r["pid"], r["process"][:30],
                r["mds_proc_cpu_1sec_pct"],
                r["mds_proc_runtime_ms"],
                r["mds_proc_invoked"],
            ))

    if result["stage_2b"]:
        d = result["stage_2b"]["derived"]
        rows = result["stage_2b"]["per_process"]
        print("\n[Stage 2b – Processes Memory]  {} processes parsed".format(len(rows)))
        print("  {:35s} {}".format("mds_top_proc_mem_used", d["mds_top_proc_mem_used"]))
        print("  {:35s} {}".format("mds_proc_mem_headroom_min", d["mds_proc_mem_headroom_min"]))
        top5 = sorted(rows, key=lambda r: r["mds_proc_mem_used"], reverse=True)[:5]
        print("  Top-5 by mem_used:")
        for r in top5:
            print("    pid={:<6d} {:30s}  used={:>12,}  alloc={:>12,}  headroom={}".format(
                r["pid"], r["process"][:30],
                r["mds_proc_mem_used"],
                r["mds_proc_mem_alloc"],
                r["mds_proc_mem_headroom"],
            ))

    if result["stage_2c"]:
        d = result["stage_2c"]["derived"]
        rows = result["stage_2c"]["all_events"]
        new  = result["stage_2c"]["new_events"]
        print("\n[Stage 2c – Process Fault Log]")
        print("  {:35s} {}".format("total log events",       len(rows)))
        print("  {:35s} {}".format("new events this poll",   d["new_events_this_poll"]))
        print("  {:35s} {}".format("mds_proc_faults_24h",    d["mds_proc_faults_24h"]))
        print("  {:35s} {}".format("last_seen_log_time",     d["last_seen_log_time"]))
        faults = [r for r in rows if r["normal_exit"] == "N"]
        if faults:
            print("  Fault events (normal_exit=N): {} total — latest 5:".format(len(faults)))
            for r in sorted(faults, key=lambda x: x["log_create_ts"] or "", reverse=True)[:5]:
                print("    {:20s} pid={:<6d}  stack={}  core={}  {}".format(
                    r["process"][:20], r["pid"],
                    r["stack"], r["core"], r["log_create_time"]
                ))

    # ── Calibrate (optional) ───────────────────────────────────────────────
    if args.calibrate:
        print("\n" + "=" * 72, file=sys.stderr)
        print("CALIBRATING thresholds from this snapshot ...", file=sys.stderr)
        proposed = calibrate_from_snapshot(
            result, config_path=args.config, write=True
        )
        print("\nProposed thresholds:", file=sys.stderr)
        for sub_name in ("cpu_score", "mem_score", "headroom_score", "fault_score"):
            p = proposed[sub_name]
            print("  {:20s} {}".format(sub_name, p), file=sys.stderr)
        print("  snapshot values:  {}".format(proposed["snapshot_values"]),
              file=sys.stderr)

    # ── Switch Health Score: system_resources component ───────────────────
    health = score_system_resources(result, config_path=args.config)
    print("\n" + "=" * 72)
    print("SWITCH HEALTH SCORE  —  system_resources component")
    print("  config : {}".format(health.get("config_source", "N/A")))
    print("  status : {}".format(health.get("calibration_status", "unknown")))
    print("=" * 72)
    print("  composite score : {:.4f}  →  {}".format(
        health["system_resources_score"], health["band"]))
    print("  sub-scores:")
    for k, v in health["sub_scores"].items():
        print("    {:20s} {:.4f}".format(k, v))
    print("  inputs:")
    for k, v in health["inputs_used"].items():
        print("    {:35s} {}".format(k, v))

    # Embed the health score into the result JSON and re-save
    result["health_score_system_resources"] = health
    out_json = json.dumps(result, indent=2, default=str)
    if args.out_json:
        with open(args.out_json, "w") as f:
            f.write(out_json)

    print("\n[Full JSON also printed below]\n")
    print(out_json)


if __name__ == "__main__":
    main()
