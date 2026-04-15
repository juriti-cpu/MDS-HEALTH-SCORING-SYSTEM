#!/usr/bin/env python

import cli
import atexit
from collections import deque
import os
import re
import shlex
import subprocess
import sys
import time
import threading
try:
    import requests
except Exception:
    requests = None
import on_switch_inference
import on_switch_health_scorer

# ============================================================
# Configuration (defaults; can be overridden by CLI flags)
# ============================================================

# Agent endpoints:
# - Local MCP Agent server (same host) is preferred when available.
# - Remote ADS endpoint remains fallback/default when local launcher is absent.
REMOTE_AGENT_BASE_URL = "http://173.39.52.149:8091"
LOCAL_AGENT_BASE_URL = "http://127.0.0.1:8091"


def _script_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except Exception:
        return "."


def _default_agent_base_url():
    local_launcher = os.path.join(_script_dir(), "start_mcp_agent.sh")
    if os.path.isfile(local_launcher):
        return LOCAL_AGENT_BASE_URL
    return REMOTE_AGENT_BASE_URL


def _env_true(name, default_value):
    raw = os.environ.get(name, None)
    if raw is None:
        return bool(default_value)
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


AGENT_BASE_URL = os.environ.get("MDS_AGENT_BASE_URL", _default_agent_base_url()).rstrip("/")
AI_SERVER_URL = os.environ.get("MDS_AI_SERVER_URL", AGENT_BASE_URL + "/completion")
AI_HTTP_TIMEOUT_SEC = 30
AI_HTTP_RETRIES = 2
AI_HTTP_BACKOFF_SEC = 1.5

# MCP Agent server for enriched queries (CDETS, Confluence, MDS docs)
MCP_AGENT_URL = os.environ.get("MDS_MCP_AGENT_URL", AGENT_BASE_URL + "/v1/mcp/query")
MCP_QUERY_TIMEOUT_SEC = 180
MCP_QUERY_BUDGET_SEC = 5
MCP_QUERY_ENABLED = True  # Set False to disable MCP lookups

# Local server auto-lifecycle controls (for mds_mcp_agent_server.py launcher).
LLM_SERVER_AUTO_START = _env_true("MDS_LLM_SERVER_AUTOSTART", True)
LLM_SERVER_HEALTH_URL = os.environ.get("MDS_LLM_SERVER_HEALTH_URL", AGENT_BASE_URL + "/health")
LLM_SERVER_START_CMD = os.environ.get("MDS_LLM_SERVER_CMD", "").strip()
LLM_SERVER_SSH_USER = os.environ.get("MDS_LLM_SERVER_SSH_USER", "").strip()
LLM_SERVER_REMOTE_START_SCRIPT = os.environ.get(
    "MDS_LLM_SERVER_REMOTE_START_SCRIPT",
    "/ws/juriti-bgl/mds-llm-p2/start_mcp_agent.sh",
).strip()
LLM_SERVER_REMOTE_START_ARGS = os.environ.get(
    "MDS_LLM_SERVER_REMOTE_START_ARGS",
    "--qwen-stop-after-request --server-stop-after-request",
).strip()
LLM_SERVER_SSH_OPTS = os.environ.get(
    "MDS_LLM_SERVER_SSH_OPTS",
    "-o BatchMode=yes -o ConnectTimeout=5",
).strip()
LLM_SERVER_START_TIMEOUT_SEC = float(os.environ.get("MDS_LLM_SERVER_START_TIMEOUT_SEC", "60"))
LLM_SERVER_IDLE_TIMEOUT_SEC = float(os.environ.get("MDS_LLM_SERVER_IDLE_TIMEOUT_SEC", "300"))
LLM_SERVER_LOG_PATH = os.environ.get("MDS_LLM_SERVER_LOG_PATH", "/tmp/mds_local_mcp_agent.log")

# Runtime state for local server management.
LLM_SERVER_PROCESS = None
LLM_SERVER_LOG_FH = None
LLM_SERVER_LAST_USED_TS = 0.0
LLM_SERVER_LOCK = threading.Lock()
LLM_SERVER_HEALTH_URL_EXPLICIT = "MDS_LLM_SERVER_HEALTH_URL" in os.environ

# Polling / history configuration
POLL_INTERVAL_SEC = 20
HISTORY_SAMPLES = 6  # 6 * 20s = 2 minutes
HISTORY_WINDOW_SEC = POLL_INTERVAL_SEC * HISTORY_SAMPLES

# Feature order MUST match the model training code
FEATURE_COLUMNS = [
    "txwait_pct_1s",
    "txwait_pct_1s_slope_2m",
    "txwait_std_2m",
    "slowport_oper_delay_ms",
    "slowport_count_delta_2m",
    "credit_not_avail_delta_2m",
    "tx_b2b_zero_delta_2m",
    "timeout_discards_delta_2m",
    "link_util_mean_2m",
    "link_util_spikiness_2m",
    "obfl_txwait_delta_ms_2m",
    "obfl_event_count_2m",
]
# Number of per-port signals expected by diagnostics/gating formatting.
EXPECTED_DATA_COUNT = 12

# These are default values; CLI flags can override them at runtime
USE_MOCK_DATA = False
DEBUG_LLM = False
DEBUG_CLI = False
SHOW_RAW_METRICS = False
FORCE_PORTS = []
RUN_ONCE = False
RUN_COMPONENT = "monitor"
LIST_COMPONENTS = False
MOCK_PROTOCOL_SCENARIO = None   # name of injected protocol failure scenario

# Named protocol failure scenarios for --mock-protocol=<name>
# Features are injected as external_features into score_protocol_health().
# Live CLI data is still collected for all other components.
_MOCK_PROTOCOL_SCENARIOS = {
    "fspf_mild": {
        "fspf_spf_computations_delta": 5,
        "fspf_adjacency_instability_5m": 1,
    },
    "fspf_severe": {
        "fspf_spf_computations_delta": 40,
        "fspf_checksum_errors_delta": 15,
        "fspf_adjacency_instability_5m": 8,
        "fspf_spf_sustained_3poll": 1,
    },
    "rscn_storm": {
        "rscn_rscn_sent_delta": 150,
        "rscn_sw_rscn_sent_delta": 80,
        "rscn_total_sent_rate_5m": 45,
    },
    "zone_merge_fail": {
        "zone_merge_rejects_sent_delta": 8,
        "zone_merge_rejects_recvd_delta": 6,
        "zone_merge_activity_5m": 12,
        "zone_reject_rate_5m": 8,
    },
    "fcdomain_instability": {
        "fcdomain_disruptive_reconfigs_delta": 6,
        "fcdomain_principal_switch_selections_delta": 4,
        "fcdomain_instability_5m": 12,
    },
    "fc2_drops": {
        "fc2_total_txdrop_delta": 800,
        "fc2_total_rxdrop_delta": 600,
        "fc2_drop_rate_5m": 3500,
        "fc2_very_bad_frames_rx_delta": 8,
    },
    "link_flap": {
        "link_flap_rate_5m": 6,
        "intf_error_rate_5m": 4,
    },
    "multi_mild": {
        "fspf_spf_computations_delta": 5,
        "rscn_rscn_sent_delta": 30,
        "fcns_reject_responses_sent_delta": 5,
    },
    "multi_severe": {
        "fspf_spf_computations_delta": 40,
        "fspf_checksum_errors_delta": 15,
        "rscn_rscn_sent_delta": 120,
        "zone_merge_rejects_sent_delta": 8,
        "fc2_drop_rate_5m": 2000,
        "fcdomain_instability_5m": 10,
    },
}

# Named system_resources failure scenarios for --mock-sysres=<name>
# Features are injected as external_overrides into score_system_resources().
_MOCK_SYSRES_SCENARIOS = {
    "cpu_spike": {
        "mds_cpu_total_used_pct": 95.0, "mds_cpu_user_pct": 80.0,
        "mds_cpu_kernel_pct": 15.0, "mds_cpu_idle_pct": 5.0,
        "mds_load_avg_1m": 8.0, "mds_load_avg_5m": 6.0,
        "cpu_slope_10m": 3.0, "cpu_delta_1poll": 40.0,
        "cpu_kernel_delta_1poll": 40.0,           # top-weighted feature (abs_w=0.128)
        "mds_top_proc_cpu_1sec_pct": 85.0,
        "mds_cpu_sustained_high_10m_final": 0.8,
    },
    "mem_leak": {
        # Memory alone is only 8% of model weight — must include elevated kernel CPU
        # (realistic: memory leak causes increased kernel CPU due to OOM/page reclaim)
        "mds_mem_used_pct": 92.0, "mds_mem_free_kb": 640000.0,
        "mds_mem_used_kb": 7360000.0, "mds_proc_mem_headroom_min": 50000.0,
        "mem_free_delta_30m_kb": -200000.0, "mds_top_proc_mem_used": 4000000.0,
        "mds_cpu_total_used_pct": 65.0, "mds_cpu_idle_pct": 35.0,
        "cpu_kernel_delta_1poll": 15.0, "cpu_slope_10m": 2.0,
    },
    "proc_crash": {
        "mds_proc_faults_24h": 5.0, "mds_top_proc_cpu_1sec_pct": 60.0,
        "mds_cpu_total_used_pct": 70.0, "mds_cpu_idle_pct": 30.0,
        "cpu_slope_10m": 2.0, "cpu_kernel_delta_1poll": 20.0,
    },
    "mild_cpu": {
        "mds_cpu_total_used_pct": 45.0, "mds_cpu_user_pct": 35.0,
        "mds_cpu_idle_pct": 55.0, "mds_load_avg_1m": 2.0,
        "cpu_delta_1poll": 15.0,
    },
}

# Named SFP transceiver failure scenarios for --mock-sfp=<name>
# Each scenario is a list of raw SFP transceiver dicts (same format as
# _parse_transceiver_output returns).  They go through the real scoring
# pipeline: build_feature_vector -> RF model -> risk 0-1.
_SFP_HEALTHY_BASE = {
    "temperature": 42.5, "voltage": 3.31, "current": 32.5,
    "tx_power": -2.8, "rx_power": -5.2,
    "temp_high_alarm": 85.0, "temp_low_alarm": -10.0,
    "volt_high_alarm": 3.6, "volt_low_alarm": 3.0,
    "curr_high_alarm": 90.0, "curr_low_alarm": 1.0,
    "tx_pwr_high_alarm": 3.0, "tx_pwr_low_alarm": -9.0,
    "rx_pwr_low_alarm": -16.0, "rx_pwr_high_alarm": 0.0,
    "rx_invalid_crcs": 0, "rx_link_failures": 0,
    "rx_sync_losses": 0, "rx_signal_losses": 0,
    "rx_invalid_words": 0, "tx_fault_count": 0,
}
_MOCK_SFP_SCENARIOS = {
    # Rx power close to low alarm -> moderate risk
    "rx_degraded": [
        dict(_SFP_HEALTHY_BASE, port="fc1/1"),
        dict(_SFP_HEALTHY_BASE, port="fc1/2"),
        dict(_SFP_HEALTHY_BASE, port="fc1/5",
             rx_power=-14.5, rx_invalid_crcs=12, rx_link_failures=2),
    ],
    # Tx fault count high + elevated current
    "tx_fault": [
        dict(_SFP_HEALTHY_BASE, port="fc1/1"),
        dict(_SFP_HEALTHY_BASE, port="fc1/2"),
        dict(_SFP_HEALTHY_BASE, port="fc1/6",
             tx_fault_count=8, current=84.0, tx_power=-7.5,
             rx_invalid_words=50),
    ],
    # Multiple SFPs failing: weak Rx, high errors, high temp
    "failing": [
        dict(_SFP_HEALTHY_BASE, port="fc1/1"),
        dict(_SFP_HEALTHY_BASE, port="fc1/5",
             temperature=78.0, current=82.0,
             tx_power=-7.8, rx_power=-15.8,
             rx_invalid_crcs=150, rx_link_failures=8,
             rx_sync_losses=45, rx_signal_losses=20,
             rx_invalid_words=500, tx_fault_count=3),
        dict(_SFP_HEALTHY_BASE, port="fc1/6",
             temperature=72.0, current=75.0,
             tx_power=-6.5, rx_power=-14.2,
             rx_invalid_crcs=80, rx_link_failures=4,
             rx_sync_losses=15, rx_signal_losses=8,
             rx_invalid_words=200, tx_fault_count=1),
    ],
    # All SFPs healthy, low risk
    "mild": [
        dict(_SFP_HEALTHY_BASE, port="fc1/1"),
        dict(_SFP_HEALTHY_BASE, port="fc1/2"),
        dict(_SFP_HEALTHY_BASE, port="fc1/5",
             rx_power=-8.0, rx_invalid_crcs=2),
    ],
}

# Named fabric (per-port slow_drain / oversubscription) failure scenarios
# for --mock-fabric=<name>.  These override the port_risks dict passed to
# compute_switch_health().
_MOCK_FABRIC_SCENARIOS = {
    "slowdrain_mild":    {"slow_drain_within_60s": 0.15, "oversubscription_within_60s": 0.0},
    "slowdrain_severe":  {"slow_drain_within_60s": 0.85, "oversubscription_within_60s": 0.05},
    "oversub_mild":      {"slow_drain_within_60s": 0.0,  "oversubscription_within_60s": 0.20},
    "oversub_severe":    {"slow_drain_within_60s": 0.05, "oversubscription_within_60s": 0.80},
    "congestion":        {"slow_drain_within_60s": 0.60, "oversubscription_within_60s": 0.55},
}

MOCK_SYSRES_SCENARIO = None
MOCK_SFP_SCENARIO = None
MOCK_FABRIC_SCENARIO = None

SUPPORTED_COMPONENTS = (
    "monitor",
    "protocol",
    "system_resources",
    "sfp",
    "composite",
)

# Alert gating profiles (horizon-aware + signal-aware)
ALERT_PROFILE = {
    60: {
        "oversub": {"window": 3, "enter_k": 2, "clear_polls": 3, "clear_margin": 0.10, "critical_thr": 0.92},
        "slowdrain": {"window": 5, "enter_k": 2, "clear_polls": 5, "clear_margin": 0.12, "critical_thr": 0.88},
    },
    180: {
        "oversub": {"window": 3, "enter_k": 3, "clear_polls": 3, "clear_margin": 0.08, "critical_thr": 0.90},
        "slowdrain": {"window": 5, "enter_k": 3, "clear_polls": 5, "clear_margin": 0.12, "critical_thr": 0.86},
    },
    300: {
        "oversub": {"window": 5, "enter_k": 4, "clear_polls": 4, "clear_margin": 0.05, "critical_thr": 0.88},
        "slowdrain": {"window": 5, "enter_k": 4, "clear_polls": 5, "clear_margin": 0.10, "critical_thr": 0.84},
    },
}
ALERT_FAST_SCORE_MIN = 0.85
ALERT_FAST_SLOPE_MIN = 0.08
ERROR_STATS_TIMEOUT_DROP_DELTA_MIN = 1.0
ERROR_STATS_CREDIT_LOSS_DELTA_MIN = 1.0
ERROR_STATS_FRAME_DROP_DELTA_MIN = 10.0

# Remember last risk state per port so we don't spam syslog
# Values: "healthy" or "suspect"
LAST_STATE = {}
ALERT_VOTE_HISTORY = {}  # key(port|signal|horizon) -> list of recent positive votes
ALERT_CLEAR_STREAK = {}  # key(port|signal|horizon) -> consecutive polls below clear threshold

# Rolling history and baselines (in-memory)
PORT_HISTORY = {}          # ifname -> deque of samples
PORT_COUNTER_BASELINES = {}  # ifname -> dict of last cumulative counters
OBFL_LAST_TS = {}          # ifname -> last seen obfl timestamp (epoch seconds)

# ============================================================
# Health scoring integration (protocol + system_resources + composite)
# ============================================================
HEALTH_PROTOCOL_CADENCE = 6   # every 6th poll = 6*20s = 120s
HEALTH_SYSRES_CADENCE = 3     # every 3rd poll = 3*20s = 60s
HEALTH_SFP_CADENCE = 15       # every 15th poll = 15*20s = 300s
HEALTH_CYCLE_COUNT = 0        # poll cycle counter
HEALTH_MGR = None             # OnSwitchHealthManager instance (lazy-init)
HEALTH_LAST_ALERT = "healthy" # last composite alert level for syslog hysteresis
HEALTH_SHOW_COMPOSITE = True  # print composite health each cycle


# ============================================================
# Local LLM/MCP server lifecycle helpers
# ============================================================

def _derive_agent_base_url(url):
    u = str(url or "").strip().rstrip("/")
    if not u:
        return ""
    low = u.lower()
    for suffix in ("/completion", "/v1/mcp/query", "/v1/chat/completions", "/health"):
        if low.endswith(suffix):
            return u[: len(u) - len(suffix)]
    return u


def _is_local_url(url):
    low = str(url or "").strip().lower()
    return (
        "127.0.0.1" in low
        or "localhost" in low
        or "[::1]" in low
        or "0.0.0.0" in low
    )


def _extract_host_from_url(url):
    text = str(url or "").strip()
    if not text:
        return ""
    m = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://([^/:]+)", text)
    if m:
        return m.group(1).strip("[]")
    # Fallback: allow bare host:port
    m = re.match(r"^([^/:]+)(?::\d+)?$", text)
    if m:
        return m.group(1).strip("[]")
    return ""


def _is_local_host(host):
    low = str(host or "").strip().lower()
    return low in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "")


def _default_remote_llm_server_cmd_tokens():
    # Build remote launcher command from configured URLs when target is non-local.
    host = _extract_host_from_url(LLM_SERVER_HEALTH_URL)
    if not host:
        host = _extract_host_from_url(AI_SERVER_URL)
    if not host:
        host = _extract_host_from_url(MCP_AGENT_URL)
    if not host or _is_local_host(host):
        return []

    ssh_target = "{}@{}".format(LLM_SERVER_SSH_USER, host) if LLM_SERVER_SSH_USER else host
    remote_cmd = str(LLM_SERVER_REMOTE_START_SCRIPT or "").strip()
    remote_args = str(LLM_SERVER_REMOTE_START_ARGS or "").strip()
    if not remote_cmd:
        return []
    if remote_args:
        remote_cmd = "{} {}".format(remote_cmd, remote_args)

    cmd = ["ssh"]
    if LLM_SERVER_SSH_OPTS:
        try:
            cmd.extend(shlex.split(LLM_SERVER_SSH_OPTS))
        except Exception:
            cmd.extend(str(LLM_SERVER_SSH_OPTS).split())
    cmd.extend([ssh_target, remote_cmd])
    return cmd


def _default_llm_server_cmd_tokens():
    launcher = os.path.join(_script_dir(), "start_mcp_agent.sh")
    # Prefer local launcher only when target endpoint is local.
    if os.path.isfile(launcher) and _is_local_url(LLM_SERVER_HEALTH_URL):
        return [launcher]
    return _default_remote_llm_server_cmd_tokens()


def _llm_server_cmd_tokens():
    raw = str(LLM_SERVER_START_CMD or "").strip()
    if raw:
        try:
            return shlex.split(raw)
        except Exception:
            return [raw]
    return _default_llm_server_cmd_tokens()


def _llm_server_has_explicit_start_cmd():
    return bool(str(LLM_SERVER_START_CMD or "").strip())


def _llm_server_health_ok(timeout_sec=2.0):
    if requests is None:
        return False
    try:
        response = requests.get(LLM_SERVER_HEALTH_URL, timeout=timeout_sec)
        response.raise_for_status()
        try:
            data = response.json()
            status = str(data.get("status", "")).strip().lower()
            if status:
                return status in ("ok", "healthy", "ready", "up")
        except Exception:
            pass
        body = (response.text or "").strip().lower()
        if '"status":"ok"' in body or '"status": "ok"' in body:
            return True
        return response.status_code < 300
    except Exception:
        return False


def _llm_server_should_manage():
    if not LLM_SERVER_AUTO_START:
        return False
    # Local endpoint: manage normally (default local launcher).
    if _is_local_url(AI_SERVER_URL) or _is_local_url(MCP_AGENT_URL) or _is_local_url(LLM_SERVER_HEALTH_URL):
        return True
    # Remote endpoint: manage with explicit start command, or generated ssh launcher.
    return _llm_server_has_explicit_start_cmd() or bool(_default_remote_llm_server_cmd_tokens())


def _close_llm_server_log():
    global LLM_SERVER_LOG_FH
    try:
        if LLM_SERVER_LOG_FH is not None:
            LLM_SERVER_LOG_FH.close()
    except Exception:
        pass
    LLM_SERVER_LOG_FH = None


def _mark_llm_server_used():
    global LLM_SERVER_LAST_USED_TS
    LLM_SERVER_LAST_USED_TS = time.time()


def _ensure_llm_server_ready():
    global LLM_SERVER_PROCESS, LLM_SERVER_LOG_FH
    if not _llm_server_should_manage():
        return
    _mark_llm_server_used()
    if _llm_server_health_ok():
        return

    with LLM_SERVER_LOCK:
        _mark_llm_server_used()
        if _llm_server_health_ok():
            return

        if LLM_SERVER_PROCESS is not None and LLM_SERVER_PROCESS.poll() is not None:
            if DEBUG_LLM:
                print("DEBUG_LLM: local agent exited with code {}".format(LLM_SERVER_PROCESS.returncode))
            LLM_SERVER_PROCESS = None
            _close_llm_server_log()

        if LLM_SERVER_PROCESS is None:
            cmd = _llm_server_cmd_tokens()
            if not cmd:
                if DEBUG_LLM:
                    print("DEBUG_LLM: local LLM auto-start enabled but no launcher command found")
                return
            try:
                LLM_SERVER_LOG_FH = open(LLM_SERVER_LOG_PATH, "ab")
            except Exception:
                LLM_SERVER_LOG_FH = None

            try:
                LLM_SERVER_PROCESS = subprocess.Popen(
                    cmd,
                    stdout=LLM_SERVER_LOG_FH,
                    stderr=LLM_SERVER_LOG_FH,
                )
                if DEBUG_LLM:
                    print("DEBUG_LLM: started local agent pid={} cmd={}".format(
                        LLM_SERVER_PROCESS.pid, " ".join(cmd)
                    ))
            except Exception as e:
                if DEBUG_LLM:
                    print("DEBUG_LLM: failed to start local agent: {}".format(e))
                LLM_SERVER_PROCESS = None
                _close_llm_server_log()
                return

        deadline = time.time() + max(5.0, float(LLM_SERVER_START_TIMEOUT_SEC))
        while time.time() < deadline:
            if _llm_server_health_ok():
                if DEBUG_LLM:
                    print("DEBUG_LLM: local agent is healthy at {}".format(LLM_SERVER_HEALTH_URL))
                return
            if LLM_SERVER_PROCESS is not None and LLM_SERVER_PROCESS.poll() is not None:
                # Start command may be a one-shot launcher (for example via ssh) that
                # exits successfully while remote service keeps starting in background.
                rc = LLM_SERVER_PROCESS.returncode
                LLM_SERVER_PROCESS = None
                _close_llm_server_log()
                if rc == 0:
                    time.sleep(1.0)
                    continue
                if DEBUG_LLM:
                    print("DEBUG_LLM: local agent launcher exited rc={}".format(rc))
                return
            time.sleep(1.0)

        if DEBUG_LLM:
            print("DEBUG_LLM: local agent did not become healthy in {}s".format(LLM_SERVER_START_TIMEOUT_SEC))


def _stop_llm_server(force=False):
    global LLM_SERVER_PROCESS
    with LLM_SERVER_LOCK:
        proc = LLM_SERVER_PROCESS
        if proc is None:
            _close_llm_server_log()
            return

        if not force:
            idle_timeout = float(LLM_SERVER_IDLE_TIMEOUT_SEC)
            if idle_timeout <= 0:
                return
            idle_for = time.time() - float(LLM_SERVER_LAST_USED_TS or 0.0)
            if idle_for < idle_timeout:
                return

        if proc.poll() is None:
            if DEBUG_LLM:
                print("DEBUG_LLM: stopping local agent pid={}".format(proc.pid))
            try:
                proc.terminate()
            except Exception:
                pass
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                time.sleep(0.2)
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
        LLM_SERVER_PROCESS = None
        _close_llm_server_log()


def _llm_server_idle_maintenance():
    try:
        _stop_llm_server(force=False)
    except Exception:
        pass


def _shutdown_local_services():
    try:
        _stop_llm_server(force=True)
    except Exception:
        pass


atexit.register(_shutdown_local_services)


# ============================================================
# CLI flag handling
# ============================================================

def _print_mock_scenarios():
    """Print all available mock scenarios grouped by component."""
    _groups = [
        ("Protocol", "--mock-protocol", _MOCK_PROTOCOL_SCENARIOS,
         "Injects raw feature overrides into protocol ML model before z-scoring."),
        ("System Resources", "--mock-sysres", _MOCK_SYSRES_SCENARIOS,
         "Injects raw feature overrides into system_resources scorer before z-scoring."),
        ("Fabric (SlowDrain / Oversub)", "--mock-fabric", _MOCK_FABRIC_SCENARIOS,
         "Overrides port_risks dict passed to compute_switch_health()."),
    ]
    print("\n=== Available Mock Scenarios ===\n")
    for label, flag, scenarios, desc in _groups:
        print("{}  ({}=<name>)".format(label, flag))
        print("  {}".format(desc))
        for name, data in sorted(scenarios.items()):
            kvs = ", ".join("{}={}".format(k, v) for k, v in sorted(data.items()))
            print("    {:<22s} {}".format(name, kvs))
        print()

    # SFP scenarios are lists of raw transceiver dicts, display differently
    print("SFP Transceiver  (--mock-sfp=<name>)")
    print("  Raw SFP transceiver dicts scored through the real RF model pipeline.")
    for name, sfp_list in sorted(_MOCK_SFP_SCENARIOS.items()):
        ports = [s.get("port", "?") for s in sfp_list]
        # Summarize key degraded fields per non-healthy port
        details = []
        for s in sfp_list:
            _diffs = []
            if s.get("rx_power", -5.2) < -10.0:
                _diffs.append("rx={:.1f}dBm".format(s["rx_power"]))
            if s.get("tx_power", -2.8) < -5.0:
                _diffs.append("tx={:.1f}dBm".format(s["tx_power"]))
            if s.get("temperature", 42.5) > 65.0:
                _diffs.append("temp={:.0f}C".format(s["temperature"]))
            if s.get("tx_fault_count", 0) > 0:
                _diffs.append("tx_faults={}".format(s["tx_fault_count"]))
            if s.get("rx_invalid_crcs", 0) > 5:
                _diffs.append("crcs={}".format(s["rx_invalid_crcs"]))
            if s.get("rx_invalid_words", 0) > 10:
                _diffs.append("inv_words={}".format(s["rx_invalid_words"]))
            if _diffs:
                details.append("{}: {}".format(s.get("port", "?"), ", ".join(_diffs)))
        summary = "; ".join(details) if details else "all healthy baselines"
        print("    {:<22s} ports=[{}]  {}".format(name, ",".join(ports), summary))
    print()

    print("Combine multiple flags:  --mock-protocol=multi_severe --mock-sysres=cpu_spike --mock-fabric=congestion")
    print()


def configure_from_argv():
    """
    Simple parsing of sys.argv to set USE_MOCK_DATA and DEBUG_LLM.

    Examples:
      python mds_ai_custom.py --mock
      python mds_ai_custom.py --debug-llm
      python mds_ai_custom.py --mock --debug
      python mds_ai_custom.py --ports=fc1/10,fc1/46
      python mds_ai_custom.py --mock-protocol=multi_severe
      python mds_ai_custom.py --mock-sysres=cpu_spike
      python mds_ai_custom.py --mock-sfp=failing
      python mds_ai_custom.py --mock-fabric=slowdrain_severe
      python mds_ai_custom.py --mock-protocol=fc2_drops --mock-sysres=mem_leak --mock-fabric=congestion
      python mds_ai_custom.py --list-mocks
    """
    global USE_MOCK_DATA, DEBUG_LLM, DEBUG_CLI, SHOW_RAW_METRICS, FORCE_PORTS, MCP_QUERY_ENABLED
    global RUN_ONCE, RUN_COMPONENT, LIST_COMPONENTS
    global MOCK_PROTOCOL_SCENARIO, MOCK_SYSRES_SCENARIO, MOCK_SFP_SCENARIO, MOCK_FABRIC_SCENARIO
    global AI_SERVER_URL, MCP_AGENT_URL
    global LLM_SERVER_AUTO_START, LLM_SERVER_HEALTH_URL, LLM_SERVER_START_CMD
    global LLM_SERVER_SSH_USER, LLM_SERVER_REMOTE_START_SCRIPT, LLM_SERVER_REMOTE_START_ARGS, LLM_SERVER_SSH_OPTS
    global LLM_SERVER_START_TIMEOUT_SEC, LLM_SERVER_IDLE_TIMEOUT_SEC, LLM_SERVER_LOG_PATH
    global LLM_SERVER_HEALTH_URL_EXPLICIT

    for arg in sys.argv[1:]:
        a = arg.lower()
        if a in ("--mock", "--use-mock"):
            USE_MOCK_DATA = True
        elif a.startswith("--mock-protocol="):
            scenario = arg.split("=", 1)[1].strip()
            if scenario in _MOCK_PROTOCOL_SCENARIOS:
                MOCK_PROTOCOL_SCENARIO = scenario
                print("MOCK_PROTOCOL: scenario='{}' features={}".format(
                    scenario, list(_MOCK_PROTOCOL_SCENARIOS[scenario].keys())))
            else:
                print("WARN: unknown --mock-protocol scenario '{}'. Available: {}".format(
                    scenario, ", ".join(sorted(_MOCK_PROTOCOL_SCENARIOS.keys()))))
        elif a.startswith("--mock-sysres="):
            scenario = arg.split("=", 1)[1].strip()
            if scenario in _MOCK_SYSRES_SCENARIOS:
                MOCK_SYSRES_SCENARIO = scenario
                print("MOCK_SYSRES: scenario='{}' features={}".format(
                    scenario, list(_MOCK_SYSRES_SCENARIOS[scenario].keys())))
            else:
                print("WARN: unknown --mock-sysres scenario '{}'. Available: {}".format(
                    scenario, ", ".join(sorted(_MOCK_SYSRES_SCENARIOS.keys()))))
        elif a.startswith("--mock-sfp="):
            scenario = arg.split("=", 1)[1].strip()
            if scenario in _MOCK_SFP_SCENARIOS:
                MOCK_SFP_SCENARIO = scenario
                _sfp_ports = [s.get("port", "?") for s in _MOCK_SFP_SCENARIOS[scenario]]
                print("MOCK_SFP: scenario='{}' ports=[{}]".format(
                    scenario, ",".join(_sfp_ports)))
            else:
                print("WARN: unknown --mock-sfp scenario '{}'. Available: {}".format(
                    scenario, ", ".join(sorted(_MOCK_SFP_SCENARIOS.keys()))))
        elif a.startswith("--mock-fabric="):
            scenario = arg.split("=", 1)[1].strip()
            if scenario in _MOCK_FABRIC_SCENARIOS:
                MOCK_FABRIC_SCENARIO = scenario
                print("MOCK_FABRIC: scenario='{}' risks={}".format(
                    scenario, _MOCK_FABRIC_SCENARIOS[scenario]))
            else:
                print("WARN: unknown --mock-fabric scenario '{}'. Available: {}".format(
                    scenario, ", ".join(sorted(_MOCK_FABRIC_SCENARIOS.keys()))))
        elif a in ("--debug-llm", "--debug"):
            DEBUG_LLM = True
        elif a in ("--debug-cli", "--debug-parse"):
            DEBUG_CLI = True
        elif a in ("--raw-metrics", "--show-raw"):
            SHOW_RAW_METRICS = True
        elif a in ("--once", "--run-once", "--single-run"):
            RUN_ONCE = True
        elif a in ("--list-components", "--components"):
            LIST_COMPONENTS = True
        elif a in ("--list-mocks",):
            _print_mock_scenarios()
            sys.exit(0)
        elif a in ("--monitor", "--full-monitor"):
            RUN_COMPONENT = "monitor"
        elif a in ("--protocol-only",):
            RUN_COMPONENT = "protocol"
            RUN_ONCE = True
        elif a in ("--system-resources-only", "--sysres-only"):
            RUN_COMPONENT = "system_resources"
            RUN_ONCE = True
        elif a in ("--sfp-only",):
            RUN_COMPONENT = "sfp"
            RUN_ONCE = True
        elif a in ("--composite-only", "--switch-health-only"):
            RUN_COMPONENT = "composite"
            RUN_ONCE = True
        elif a.startswith("--component="):
            requested = _normalize_component_name(arg.split("=", 1)[1].strip())
            if requested in SUPPORTED_COMPONENTS:
                RUN_COMPONENT = requested
                if requested != "monitor":
                    RUN_ONCE = True
            else:
                print("WARN: unsupported component '{}'; use --list-components".format(
                    arg.split("=", 1)[1].strip()
                ))
        elif a.startswith("--ports="):
            raw = arg.split("=", 1)[1]
            FORCE_PORTS = [p.strip() for p in raw.split(",") if p.strip()]
        elif a in ("--mcp",):
            MCP_QUERY_ENABLED = True
        elif a in ("--no-mcp",):
            MCP_QUERY_ENABLED = False
        elif a in ("--auto-llm-server",):
            LLM_SERVER_AUTO_START = True
        elif a in ("--no-auto-llm-server",):
            LLM_SERVER_AUTO_START = False
        elif a.startswith("--agent-base-url="):
            base = arg.split("=", 1)[1].strip().rstrip("/")
            if base:
                AI_SERVER_URL = base + "/completion"
                MCP_AGENT_URL = base + "/v1/mcp/query"
                if not LLM_SERVER_HEALTH_URL_EXPLICIT:
                    LLM_SERVER_HEALTH_URL = base + "/health"
        elif a.startswith("--ai-url="):
            AI_SERVER_URL = arg.split("=", 1)[1].strip()
            if not LLM_SERVER_HEALTH_URL_EXPLICIT:
                base = _derive_agent_base_url(AI_SERVER_URL)
                if base:
                    LLM_SERVER_HEALTH_URL = base.rstrip("/") + "/health"
        elif a.startswith("--mcp-url="):
            MCP_AGENT_URL = arg.split("=", 1)[1].strip()
        elif a.startswith("--llm-server-health-url="):
            LLM_SERVER_HEALTH_URL = arg.split("=", 1)[1].strip()
            LLM_SERVER_HEALTH_URL_EXPLICIT = True
        elif a.startswith("--llm-server-cmd="):
            LLM_SERVER_START_CMD = arg.split("=", 1)[1].strip()
        elif a.startswith("--llm-server-ssh-user="):
            LLM_SERVER_SSH_USER = arg.split("=", 1)[1].strip()
        elif a.startswith("--llm-server-remote-script="):
            LLM_SERVER_REMOTE_START_SCRIPT = arg.split("=", 1)[1].strip()
        elif a.startswith("--llm-server-remote-args="):
            LLM_SERVER_REMOTE_START_ARGS = arg.split("=", 1)[1].strip()
        elif a.startswith("--llm-server-ssh-opts="):
            LLM_SERVER_SSH_OPTS = arg.split("=", 1)[1].strip()
        elif a.startswith("--llm-server-start-timeout="):
            try:
                LLM_SERVER_START_TIMEOUT_SEC = float(arg.split("=", 1)[1].strip())
            except Exception:
                pass
        elif a.startswith("--llm-server-idle-timeout="):
            try:
                LLM_SERVER_IDLE_TIMEOUT_SEC = float(arg.split("=", 1)[1].strip())
            except Exception:
                pass
        elif a.startswith("--llm-server-log="):
            LLM_SERVER_LOG_PATH = arg.split("=", 1)[1].strip()


def _normalize_component_name(value):
    """Normalize user-provided component names to canonical identifiers."""
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "all": "monitor",
        "full": "monitor",
        "monitoring": "monitor",
        "protocol_health": "protocol",
        "system": "system_resources",
        "system_resource": "system_resources",
        "systemresources": "system_resources",
        "sysres": "system_resources",
        "resources": "system_resources",
        "sfp_health": "sfp",
        "transceiver": "sfp",
        "switch_health": "composite",
        "overall": "composite",
    }
    return aliases.get(raw, raw)


def _print_supported_components():
    print("Supported components:")
    print("  monitor           Full MDS AI monitor cycle")
    print("  protocol          Protocol health scorer")
    print("  system_resources  CPU / memory / process health scorer")
    print("  sfp               SFP transceiver health scorer")
    print("  composite         Composite switch health from available components")


# ============================================================
# Demo / mock data section (optional)
# ============================================================

def get_mock_query_data():
    """
    Returns hardcoded telemetry data to test the AI logic.

    In production you should use live data instead.
    """
    return [
        # Healthy-ish port
        {
            "port": "fc1/1",
            "txwait_pct_1s": "0.5",
            "txwait_pct_1s_slope_2m": "0.1",
            "txwait_std_2m": "0.2",
            "slowport_oper_delay_ms": "1",
            "slowport_count_delta_2m": "0",
            "credit_not_avail_delta_2m": "0",
            "tx_b2b_zero_delta_2m": "1",
            "timeout_discards_delta_2m": "0",
            "link_util_mean_2m": "40",
            "link_util_spikiness_2m": "5",
            "obfl_txwait_delta_ms_2m": "0",
            "obfl_event_count_2m": "0",
            "obfl_timeout_drop_delta_2m": "0",
            "obfl_credit_loss_delta_2m": "0",
            "obfl_frame_drop_delta_2m": "0",
        },

        # Oversubscribed / busy but not slow-drain
        {
            "port": "fc1/2",
            "txwait_pct_1s": "3",
            "txwait_pct_1s_slope_2m": "1.5",
            "txwait_std_2m": "1.2",
            "slowport_oper_delay_ms": "3",
            "slowport_count_delta_2m": "0",
            "credit_not_avail_delta_2m": "0",
            "tx_b2b_zero_delta_2m": "6",
            "timeout_discards_delta_2m": "1",
            "link_util_mean_2m": "90",
            "link_util_spikiness_2m": "6",
            "obfl_txwait_delta_ms_2m": "80",
            "obfl_event_count_2m": "1",
            "obfl_timeout_drop_delta_2m": "0",
            "obfl_credit_loss_delta_2m": "0",
            "obfl_frame_drop_delta_2m": "2",
        },

        # True slow-drain style sample: high TxWait, slowport delay, IOPS crash
        {
            "port": "fc1/3",
            "txwait_pct_1s": "70",
            "txwait_pct_1s_slope_2m": "12",
            "txwait_std_2m": "20",
            "slowport_oper_delay_ms": "120",
            "slowport_count_delta_2m": "6",
            "credit_not_avail_delta_2m": "10",
            "tx_b2b_zero_delta_2m": "40",
            "timeout_discards_delta_2m": "120",
            "link_util_mean_2m": "25",
            "link_util_spikiness_2m": "10",
            "obfl_txwait_delta_ms_2m": "1200",
            "obfl_event_count_2m": "5",
            "obfl_timeout_drop_delta_2m": "5",
            "obfl_credit_loss_delta_2m": "1",
            "obfl_frame_drop_delta_2m": "25",
        },
    ]


# ============================================================
# Port discovery from "show interface brief"
# ============================================================

def discover_fc_ports_with_speed():
    """
    Discover FC interfaces + their operational speeds from 'show interface brief'.

    Active ports: status in ('up', 'trunking').
    Inactive ports: all other FC ports (down, init, sfpAbsent, etc.).

    Returns:
      (active_ports, speed_map, inactive_ports, intf_brief_output)

      active_ports        -> ["fc1/1", "fc1/5", ...]
      speed_map           -> {"fc1/1": 16.0, "fc1/5": 8.0, ...}   # Gbps
      inactive_ports      -> [("fc1/4", "down"), ("fc1/6", "sfpabsent"), ...]
      intf_brief_output   -> raw CLI output (reused by get_live_query_data)
    """
    active_ports = []
    speed_map = {}
    inactive_ports = []

    try:
        out = cli.cli("show interface brief")
    except Exception as e:
        print("Failed to run 'show interface brief': {}".format(e))
        return active_ports, speed_map, inactive_ports, ""

    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line.startswith("fc"):
            continue

        # Example line (your sample):
        # fc1/7  1  E  auto  trunking  swl  TE  8  --  core
        parts = line.split()
        if len(parts) < 5:
            continue

        intf = parts[0]
        status = parts[4].lower()

        if status in ("up", "trunking"):
            active_ports.append(intf)

            # Speed is typically the 8th column (index 7) in Gbps
            speed_gbps = None
            if len(parts) >= 8:
                try:
                    maybe_speed = parts[7]
                    if maybe_speed != "--":
                        speed_gbps = float(maybe_speed)
                except Exception:
                    speed_gbps = None
            if speed_gbps:
                speed_map[intf] = speed_gbps
        else:
            inactive_ports.append((intf, status))

    return active_ports, speed_map, inactive_ports, out


# ============================================================
# Live data collection from NX-OS CLI
# ============================================================

def _mean(values):
    if not values:
        return 0.0
    return sum(values) / float(len(values))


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


def _std(values):
    if not values:
        return 0.0
    m = _mean(values)
    return float((sum((x - m) ** 2 for x in values) / float(len(values))) ** 0.5)


def _parse_txwait_pct_1s(line):
    m = re.search(
        r"Percentage\s+Tx(?:Wait| credits not available).*?:\s*([0-9.]+)%",
        line,
        re.IGNORECASE,
    )
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    return None


def _parse_b2b_zero_transitions(line):
    # Both TX and RX lines exist; only the TX one should feed "tx_b2b_*" features.
    if re.search(r"\b(?:Transmit|Tx)\b.*B2B.*transitions to zero", line, re.IGNORECASE):
        try:
            return float(line.split()[0])
        except Exception:
            return None
    return None


def _parse_timeout_discards(line):
    if re.search(r"\btimeout discards\b", line, re.IGNORECASE):
        try:
            return float(line.split()[0])
        except Exception:
            return None
    return None


def _extract_counter_by_patterns(line, patterns):
    """
    Extract counter value from a CLI line using pattern variants.
    Each regex should have exactly one capture group for the numeric value.
    """
    clean = line.replace(",", "")
    for pat in patterns:
        m = re.search(pat, clean, re.IGNORECASE)
        if not m:
            continue
        val = m.group(1)
        try:
            return float(val)
        except Exception:
            continue
    return None


def _parse_crc_fcs_errors(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:invalid\s+)?crc(?:/fcs)?",
            r"(?:invalid\s+)?crc(?:/fcs)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_invalid_transmission_words(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*invalid\s+transmission\s+words?",
            r"invalid\s+transmission\s+words?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_encoding_errors(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*encoding\s+errors?",
            r"encoding\s+errors?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_link_failures(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*link\s+failures?",
            r"link\s+failures?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_link_reset_in(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*link\s+reset\s+in",
            r"link\s+reset\s+in\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_link_reset_out(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*link\s+reset\s+out",
            r"link\s+reset\s+out\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_input_frames(line):
    return _extract_counter_by_patterns(
        line,
        [
            r"([0-9]+(?:\.[0-9]+)?)\s*frames\s+input",
            r"input\s+frames\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )


def _parse_port_oper_state(output, ifname):
    """
    Parse operational state from 'show interface <ifname>' output.
    """
    want = str(ifname).strip().lower()
    for raw_line in output.splitlines():
        line = raw_line.strip()
        low = line.lower()
        if want not in low:
            continue
        if " is " not in low:
            continue
        state = low.split(" is ", 1)[1].split()[0]
        if state == "errdisabled":
            state = "err-disabled"
        return state
    return "unknown"


def _parse_output_bps(line):
    if re.search(r"\boutput rate\b", line, re.IGNORECASE) and re.search(r"\bbits/sec\b", line, re.IGNORECASE):
        try:
            tokens = line.replace(",", "").split()
            low = [t.lower() for t in tokens]
            if "rate" not in low:
                return None
            idx = low.index("rate") + 1
            if idx >= len(tokens):
                return None
            return float(tokens[idx])
        except Exception:
            return None
    return None


def _extract_port(line):
    m = re.search(r"\bfc\d+/\d+\b", line)
    if m:
        return m.group(0)
    return None


def _extract_fc_port_number(ifname):
    m = re.search(r"^fc\d+/(\d+)$", str(ifname).strip().lower())
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _merge_error_stats(dst, src):
    for port, counters in src.items():
        dport = dst.setdefault(port, {})
        for cname, entry in counters.items():
            cur = dport.get(cname)
            cur_ts = -1.0
            if cur and isinstance(cur, dict):
                cur_ts = float(cur.get("ts", -1.0))
            new_ts = -1.0
            try:
                new_ts = float(entry.get("ts", -1.0))
            except Exception:
                new_ts = -1.0
            if cur is None or new_ts >= cur_ts:
                dport[cname] = entry


def _counter_count(error_stats_counters, required_terms):
    if not isinstance(error_stats_counters, dict):
        return 0.0
    terms = [str(t).upper() for t in required_terms]
    best = 0.0
    for cname, payload in error_stats_counters.items():
        up = str(cname).upper()
        if not all(t in up for t in terms):
            continue
        try:
            val = float(payload.get("count", 0.0))
        except Exception:
            val = 0.0
        if val > best:
            best = val
    return best


def _parse_slowport_monitor_events(output):
    data = {}
    saw_module_only = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.lower().startswith("module:") and "slowport detected" in line.lower():
            saw_module_only = True
            continue

        port = _extract_port(line)
        if not port:
            continue

        oper_delay = None
        count = None

        m_delay = re.search(r"(?:oper(?:ational)?\s*delay|oper-delay).*?([0-9.]+)", line, re.IGNORECASE)
        if m_delay:
            try:
                oper_delay = float(m_delay.group(1))
            except Exception:
                oper_delay = None

        m_count = re.search(r"(?:count|events|detections)\s*[:=]?\s*([0-9]+)", line, re.IGNORECASE)
        if m_count:
            try:
                count = float(m_count.group(1))
            except Exception:
                count = None

        if oper_delay is None or count is None:
            numbers = [float(x) for x in re.findall(r"\b[0-9]+(?:\.[0-9]+)?\b", line)]
            if oper_delay is None and len(numbers) >= 1:
                oper_delay = numbers[-2] if len(numbers) >= 2 else numbers[-1]
            if count is None and len(numbers) >= 1:
                count = numbers[-1]

        data[port] = {
            "oper_delay_ms": oper_delay if oper_delay is not None else 0.0,
            "event_count": count if count is not None else 0.0,
        }

    if DEBUG_CLI and not data:
        if saw_module_only:
            print("DEBUG_CLI: slowport-monitor-events is module-level only (no per-port data).")
        else:
            print("DEBUG_CLI: No slowport-monitor-events parsed.")
    return data


def _parse_credit_not_avail(output):
    data = {}
    saw_module_only = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.lower().startswith("module:") and "number of events logged" in line.lower():
            saw_module_only = True
            continue

        port = _extract_port(line)
        if not port:
            continue

        count = None
        m_count = re.search(r"(?:count|events|credit-not-available)\s*[:=]?\s*([0-9]+)", line, re.IGNORECASE)
        if m_count:
            try:
                count = float(m_count.group(1))
            except Exception:
                count = None
        if count is None:
            numbers = [float(x) for x in re.findall(r"\b[0-9]+(?:\.[0-9]+)?\b", line)]
            if numbers:
                count = numbers[-1]
        data[port] = {
            "event_count": count if count is not None else 0.0,
        }

    if DEBUG_CLI and not data:
        if saw_module_only:
            print("DEBUG_CLI: credit-not-available is module-level only (no per-port data).")
        else:
            print("DEBUG_CLI: No credit-not-available events parsed.")
    return data


def _parse_module_level_counter(output, terms):
    """
    Best-effort parser for module-scope lines such as:
      Module: 1 ... number of events logged: 123
    Returns summed count across matching module lines, or None if not found.
    """
    total = 0.0
    found = False
    term_list = [str(t).lower() for t in terms]

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if "module" not in low:
            continue
        if not all(t in low for t in term_list):
            continue

        nums = re.findall(r"\b[0-9]+(?:\.[0-9]+)?\b", line)
        if not nums:
            continue
        try:
            total += float(nums[-1])
            found = True
        except Exception:
            continue

    if not found:
        return None
    return total


def _parse_timestamp(line):
    patterns = [
        r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
        r"(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})",
        r"(\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})",
        r"([A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2})",
        r"([A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2} \d{4})",
    ]
    for pattern in patterns:
        m = re.search(pattern, line)
        if not m:
            continue
        text = m.group(1)
        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%m/%d/%y %H:%M:%S",
            "%b %d %H:%M:%S",
            "%a %b %d %H:%M:%S %Y",
        ):
            try:
                ts = time.strptime(text, fmt)
                if fmt == "%b %d %H:%M:%S":
                    now = time.localtime()
                    ts = time.strptime("{} {}".format(now.tm_year, text), "%Y %b %d %H:%M:%S")
                return time.mktime(ts)
            except Exception:
                continue
    return None


def _parse_obfl_error_stats(output):
    """
    Parse OBFL error-stats entries of the form:
      fc9/1 | F32_TMM_PORT_TIMEOUT_DROP |
           9273 |01/10/26 07:39:51
    Returns:
      { "fc9/1": { "F32_TMM_PORT_TIMEOUT_DROP": {"count": 9273.0, "ts": ...}, ... } }
    """
    data = {}
    pending = None

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_head = re.match(r"^(fc\d+/\d+)\s*\|\s*([A-Za-z0-9_]+)\s*\|", line)
        if m_head:
            pending = (m_head.group(1), m_head.group(2))
            continue

        if not pending:
            continue

        m_tail = re.search(r"([0-9]+)\s*\|\s*(\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})", line)
        if not m_tail:
            if line.startswith("---") or line.lower().startswith("module:"):
                pending = None
            continue

        try:
            count = float(m_tail.group(1))
        except Exception:
            count = 0.0
        ts_text = m_tail.group(2)
        ts = _parse_timestamp(ts_text)
        if ts is None:
            ts = -1.0

        port, counter = pending
        per_port = data.setdefault(port, {})
        prev = per_port.get(counter)
        prev_ts = -1.0
        if prev and isinstance(prev, dict):
            prev_ts = float(prev.get("ts", -1.0))
        if prev is None or ts >= prev_ts:
            per_port[counter] = {"count": count, "ts": ts}

        pending = None

    return data


def _parse_obfl_txwait(output):
    per_port = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        port = _extract_port(line)
        if not port:
            continue

        # Prefer table format: | fc1/10 | ... | 2.5us ticks | seconds | ... | Timestamp |
        if "|" in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 6:
                # Columns: Interface, Virtual Link, ticks, seconds, Congestion, Timestamp
                seconds_field = parts[3]
                ts_field = parts[5]
                try:
                    delta_sec = float(seconds_field)
                    delta_ms = delta_sec * 1000.0
                except Exception:
                    delta_ms = None
                ts = _parse_timestamp(ts_field)
                if delta_ms is not None:
                    per_port.setdefault(port, []).append((ts, delta_ms))
                continue

        # Fallback: look for explicit ms in the line
        m_delta = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*ms", line, re.IGNORECASE)
        if not m_delta:
            continue
        try:
            delta_ms = float(m_delta.group(1))
        except Exception:
            continue
        ts = _parse_timestamp(line)
        per_port.setdefault(port, []).append((ts, delta_ms))

    result = {}
    for port, events in per_port.items():
        last_ts = OBFL_LAST_TS.get(port)
        delta_ms = 0.0
        event_count = 0.0
        max_ts = last_ts

        for ts, dm in events:
            if ts is None:
                continue
            if last_ts is None or ts > last_ts:
                delta_ms += dm
                event_count += 1.0
                if max_ts is None or ts > max_ts:
                    max_ts = ts

        if max_ts is not None:
            OBFL_LAST_TS[port] = max_ts

        result[port] = {
            "delta_ms": delta_ms,
            "event_count": event_count,
        }

    if DEBUG_CLI and not result:
        print("DEBUG_CLI: No OBFL txwait events parsed.")
    return result


def _state_to_health_score(state_text):
    s = str(state_text or "").strip().lower()
    if s in ("up", "online", "active", "enabled", "ok", "good", "ready", "stable", "trunking"):
        return 100.0
    if s in ("init", "initializing", "warmup", "degraded", "warning", "warn", "syncing"):
        return 60.0
    if s in ("down", "failed", "fail", "error", "offline", "disabled", "suspended", "unknown"):
        return 0.0
    return 50.0


def _parse_fc2_subsystem_state(output):
    """Parse 'show fcdomain' output for FC domain subsystem state.
    Returns a state string like 'stable', 'enabled', 'unknown'.
    """
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.search(r"\bState\s*:\s*([A-Za-z0-9_-]+)", line)
        if m:
            val = m.group(1).strip().lower()
            if val in ("stable", "enabled"):
                return val
    for raw_line in output.splitlines():
        m = re.search(r"\bState\s*:\s*([A-Za-z0-9_-]+)", raw_line.strip())
        if m:
            return m.group(1).strip().lower()
    low_all = output.lower()
    if "principal switch" in low_all:
        return "stable"
    return "unknown"

def _parse_fc2_interface_state(output, ifname):
    """Parse 'show interface fcX/Y' output for port operational state.
    First line pattern: 'fc1/5 is trunking', 'fc1/1 is up', 'fc1/2 is down (SFP not present)'
    """
    state = {
        "fc2_state": "unknown",
        "mac_state": "unknown",
        "access_state": "unknown",
        "summary_state": "unknown",
    }
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Match "fc1/5 is trunking", "fc1/5 is up", "fc1/5 is down (...)"
        m = re.match(r"(fc\d+/\d+)\s+is\s+(\S+)", line, re.IGNORECASE)
        if m:
            port_state = m.group(2).strip().lower()
            state["fc2_state"] = port_state
            # Map to summary
            if port_state in ("up", "trunking", "active", "online"):
                state["summary_state"] = "up"
            elif port_state in ("down", "nooperationalmembers"):
                state["summary_state"] = "down"
            elif port_state in ("initializing", "init"):
                state["summary_state"] = "degraded"
            else:
                state["summary_state"] = port_state
            break
    return state

def _parse_fc2_mac_table_count(output):
    """Parse 'show fcns database' output for total name server entry count.
    Looks for 'Total number of entries = N'.
    """
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m_total = re.search(r"[Tt]otal\s+number\s+of\s+entries\s*=\s*([0-9]+)", line)
        if m_total:
            try:
                return float(m_total.group(1))
            except Exception:
                pass
    # Fallback: count FCID lines (0xNNNNNN pattern)
    count = 0
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.search(r"\b0x[0-9a-fA-F]{6}\b", line):
            count += 1
    return float(count)

def _parse_fc2_counters(output):
    """Parse 'show fc2 port brief' output for aggregate FC2 port counters.
    Sums TXPKTS/TXDROP/TXERR/RXPKTS/RXDROP across all port indices in the FC statistics table.
    """
    out = {
        "zone_deny": 0.0,
        "no_route": 0.0,
        "mac_miss": 0.0,
        "acl_deny": 0.0,
        "total_drops": 0.0,
        "input_frames": 0.0,
        "output_frames": 0.0,
        "input_bytes": 0.0,
        "output_bytes": 0.0,
    }
    # Parse the FC statistics table rows:
    #  IX ST MODE EMUL   TXPKTS   TXDROP    TXERR   RXPKTS   RXDROP
    #   7  U    1    0   189083        0        0  2200711        0
    in_fc_stats = False
    in_lb_stats = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("FC statistics"):
            in_fc_stats = True
            in_lb_stats = False
            continue
        if line.startswith("LB statistics"):
            in_fc_stats = False
            in_lb_stats = True
            continue
        if line.startswith("IX ") or line.startswith("IX\t"):
            continue  # header row
        if in_fc_stats:
            # Row: IX ST MODE EMUL TXPKTS TXDROP TXERR RXPKTS RXDROP
            parts = line.split()
            if len(parts) >= 9:
                try:
                    txpkts = float(parts[4])
                    txdrop = float(parts[5])
                    txerr = float(parts[6])
                    rxpkts = float(parts[7])
                    rxdrop = float(parts[8])
                    out["output_frames"] += txpkts
                    out["input_frames"] += rxpkts
                    out["total_drops"] += txdrop + txerr + rxdrop
                except (ValueError, IndexError):
                    pass
    # Parse fc2_very_bad_frames_rx count from the first line
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m = re.search(r"(\d+)\s+fc2_very_bad_frames_rx", line)
        if m:
            try:
                out["mac_miss"] = float(m.group(1))
            except Exception:
                pass
            break
    return out

def _count_regex_lines(output, pattern):
    cre = re.compile(pattern, re.IGNORECASE)
    count = 0
    for raw_line in output.splitlines():
        if cre.search(raw_line):
            count += 1
    return float(count)


def _parse_link_flap_events(output, ifname):
    """
    Parse IF_UP/IF_DOWN syslog entries for a port and classify pattern:
      none | single | burst | periodic | random
    """
    want = str(ifname or "").strip().lower()
    times = []
    total = 0.0

    for raw_line in output.splitlines():
        line = raw_line.strip()
        low = line.lower()
        if "if_up" not in low and "if_down" not in low:
            continue
        if want and want not in low:
            continue
        total += 1.0
        ts = _parse_timestamp(line)
        if ts is not None:
            times.append(ts)

    if not times:
        pattern = "none" if total <= 0 else "single"
        return {"count_total": total, "pattern": pattern}

    times.sort()
    if len(times) <= 1:
        return {"count_total": total, "pattern": "single"}

    intervals = []
    for i in range(1, len(times)):
        intervals.append(max(0.0, float(times[i] - times[i - 1])))
    if not intervals:
        return {"count_total": total, "pattern": "single"}

    span = float(times[-1] - times[0])
    mean_gap = _mean(intervals)
    std_gap = _std(intervals)
    # Burst: many events in a short time.
    if len(times) >= 3 and span <= 300.0:
        pat = "burst"
    # Periodic: intervals are fairly regular.
    elif mean_gap > 0 and (std_gap / mean_gap) <= 0.25 and len(intervals) >= 2:
        pat = "periodic"
    else:
        pat = "random"
    return {"count_total": total, "pattern": pat}


def _get_history(port):
    if port not in PORT_HISTORY:
        PORT_HISTORY[port] = deque(maxlen=HISTORY_SAMPLES)
    return PORT_HISTORY[port]


def _update_baseline(port, key, current):
    baselines = PORT_COUNTER_BASELINES.setdefault(port, {})
    prev = baselines.get(key, current)
    baselines[key] = current
    return max(0.0, current - prev)


def _parse_runtime_interface_brief_metrics(output):
    """
    Parse runtime switch-wide port utilization metrics from:
      show interface brief

    Returns:
      {
        "used_port_count": float,
        "port_utilization_pct": float,
        "ports_in_error_state": float,
        "port_type_counts": {"F": int, "E": int, "TE": int, "NP": int},
        "port_type_distribution": "F=<n>,E=<n>,TE=<n>,NP=<n>"
      }
    """
    total_fc_ports = 0
    used_port_count = 0
    ports_in_error_state = 0
    type_counts = {"F": 0, "E": 0, "TE": 0, "NP": 0}

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line.startswith("fc"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue

        total_fc_ports += 1
        state = parts[4].strip().lower()
        if state in ("up", "trunking"):
            used_port_count += 1
        if state in ("errdisabled", "err-disabled", "isolated", "suspended", "failure", "failed"):
            ports_in_error_state += 1

        ptype = ""
        if len(parts) >= 7:
            ptype = parts[6].strip().upper()
        if not ptype and len(parts) >= 3:
            ptype = parts[2].strip().upper()

        if ptype.startswith("TE"):
            type_counts["TE"] += 1
        elif ptype.startswith("NP"):
            type_counts["NP"] += 1
        elif ptype.startswith("E"):
            type_counts["E"] += 1
        elif ptype.startswith("F"):
            type_counts["F"] += 1

    util_pct = 0.0
    if total_fc_ports > 0:
        util_pct = (float(used_port_count) / float(total_fc_ports)) * 100.0

    return {
        "used_port_count": float(used_port_count),
        "port_utilization_pct": float(util_pct),
        "ports_in_error_state": float(ports_in_error_state),
        "port_type_counts": dict(type_counts),
        "port_type_distribution": "F={f},E={e},TE={te},NP={np}".format(
            f=type_counts["F"],
            e=type_counts["E"],
            te=type_counts["TE"],
            np=type_counts["NP"],
        ),
    }


def get_live_query_data(ports, speed_map, intf_brief_output=""):
    """
    Collect real telemetry for the given list of Fibre Channel ports using NX-OS CLI.

    ports: list like ["fc1/7", "fc1/8", ...]
    speed_map: {"fc1/7": 8.0, ...} in Gbps (from show interface brief)
    intf_brief_output: pre-fetched 'show interface brief' output (avoids duplicate CLI call)

    Returns a list of dicts, each with the same keys we used in get_mock_query_data().
    """

    results = []

    # Shared CLI calls once per cycle
    slowport_data = {}
    credit_data = {}
    obfl_data = {}
    error_stats_data = {}
    module_data = {}
    slowport_out = ""
    credit_out = ""
    obfl_out = ""
    fc2_out = ""
    fc2_counters_out = ""
    fc2_mac_out = ""
    fc2_syslog_out = ""
    vsan_syslog_out = ""
    cfg_log_out = ""
    flap_log_out = ""
    fc2_subsystem_state = "unknown"
    fc2_subsystem_health = 50.0
    fc2_mac_table_count = 0.0
    fc2_frame_drops_total = 0.0
    fc2_zone_deny_total = 0.0
    fc2_input_frames_total = 0.0
    fc2_output_frames_total = 0.0
    fc2_input_bytes_total = 0.0
    fc2_output_bytes_total = 0.0
    fc2_syslog_events_total = 0.0
    fc2_vsan_changes_total = 0.0
    cfg_change_events_total = 0.0
    runtime_used_port_count = 0.0
    runtime_port_utilization_pct = 0.0
    runtime_ports_in_error_state = 0.0
    runtime_port_type_distribution = "F=0,E=0,TE=0,NP=0"
    runtime_port_type_f_count = 0.0
    runtime_port_type_e_count = 0.0
    runtime_port_type_te_count = 0.0
    runtime_port_type_np_count = 0.0

    try:
        slowport_out = cli.cli("show process creditmon slowport-monitor-events")
        slowport_data = _parse_slowport_monitor_events(slowport_out)
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: slowport-monitor-events failed: {}".format(e))

    try:
        credit_out = cli.cli("show system internal snmp credit-not-available")
        credit_data = _parse_credit_not_avail(credit_out)
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: credit-not-available failed: {}".format(e))

    try:
        obfl_out = cli.cli("show logging onboard txwait")
        obfl_data = _parse_obfl_txwait(obfl_out)
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: OBFL txwait failed: {}".format(e))

    # FC2 + logs (Sheet1 R69-R78)
    try:
        fc2_out = cli.cli("show fcdomain")
        fc2_subsystem_state = _parse_fc2_subsystem_state(fc2_out)
        fc2_subsystem_health = _state_to_health_score(fc2_subsystem_state)
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: show fcdomain (fc2 subsystem) failed: {}".format(e))

    try:
        fc2_counters_out = cli.cli("show fc2 port brief")
        fc2_counts = _parse_fc2_counters(fc2_counters_out)
        fc2_frame_drops_total = float(fc2_counts.get("total_drops", 0.0))
        fc2_zone_deny_total = float(fc2_counts.get("zone_deny", 0.0))
        fc2_input_frames_total = float(fc2_counts.get("input_frames", 0.0))
        fc2_output_frames_total = float(fc2_counts.get("output_frames", 0.0))
        fc2_input_bytes_total = float(fc2_counts.get("input_bytes", 0.0))
        fc2_output_bytes_total = float(fc2_counts.get("output_bytes", 0.0))
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: show fc2 port brief (fc2 counters) failed: {}".format(e))

    try:
        fc2_mac_out = cli.cli("show fcns database")
        fc2_mac_table_count = _parse_fc2_mac_table_count(fc2_mac_out)
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: show fcns database (fc2 mac count) failed: {}".format(e))

    try:
        fc2_syslog_out = cli.cli("show logging logfile | include FC2|FC-MAC|fc_mac|ZONE_MGR|FCFWD")
        fc2_syslog_events_total = _count_regex_lines(
            fc2_syslog_out, r"FC2|FC-MAC|fc_mac|ZONE_MGR|FCFWD"
        )
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: FC2 syslog query failed: {}".format(e))

    try:
        vsan_syslog_out = cli.cli("show logging logfile | include VSAN")
        fc2_vsan_changes_total = _count_regex_lines(vsan_syslog_out, r"VSAN")
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: VSAN syslog query failed: {}".format(e))

    try:
        cfg_log_out = cli.cli("show accounting log | include zone|vsan|interface|fspf|switchname")
        cfg_change_events_total = _count_regex_lines(
            cfg_log_out, r"zone|vsan|interface|fspf|switchname"
        )
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: accounting log query failed: {}".format(e))

    try:
        flap_log_out = cli.cli("show logging logfile | include IF_UP|IF_DOWN")
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: link flap log query failed: {}".format(e))

    # Sheet1 R55-R58 runtime utilization metrics.
    # Reuse pre-fetched 'show interface brief' output if available.
    try:
        intf_brief_out = intf_brief_output if intf_brief_output else cli.cli("show interface brief")
        runtime_metrics = _parse_runtime_interface_brief_metrics(intf_brief_out)
        runtime_used_port_count = float(runtime_metrics.get("used_port_count", 0.0))
        runtime_port_utilization_pct = float(runtime_metrics.get("port_utilization_pct", 0.0))
        runtime_ports_in_error_state = float(runtime_metrics.get("ports_in_error_state", 0.0))
        runtime_port_type_distribution = str(
            runtime_metrics.get("port_type_distribution", "F=0,E=0,TE=0,NP=0")
        )
        runtime_types = runtime_metrics.get("port_type_counts", {})
        runtime_port_type_f_count = float(runtime_types.get("F", 0.0))
        runtime_port_type_e_count = float(runtime_types.get("E", 0.0))
        runtime_port_type_te_count = float(runtime_types.get("TE", 0.0))
        runtime_port_type_np_count = float(runtime_types.get("NP", 0.0))
    except Exception as e:
        if DEBUG_CLI:
            print("DEBUG_CLI: runtime interface brief parse failed: {}".format(e))

    # OBFL error-stats is queried by FC port index (e.g., "port 1" -> fc*/1).
    # Query unique indexes from monitored interfaces, then merge parsed rows.
    seen_port_indexes = []
    seen_set = set()
    for ifname in ports:
        pidx = _extract_fc_port_number(ifname)
        if pidx is None:
            continue
        if pidx in seen_set:
            continue
        seen_set.add(pidx)
        seen_port_indexes.append(pidx)

    for pidx in seen_port_indexes:
        cmd = "show logging onboard error-stats port {}".format(pidx)
        try:
            err_out = cli.cli(cmd)
            parsed = _parse_obfl_error_stats(err_out)
            _merge_error_stats(error_stats_data, parsed)
        except Exception as e:
            if DEBUG_CLI:
                print("DEBUG_CLI: error-stats failed for port {}: {}".format(pidx, e))

    # Module-level counters (dev helper only): convert cumulative module counts to deltas.
    module_slowport_total = _parse_module_level_counter(slowport_out, ("slowport",))
    if module_slowport_total is not None:
        module_data["slowport_count_delta_2m"] = _update_baseline(
            "__module__", "slowport_event_count", float(module_slowport_total)
        )
    module_credit_total = _parse_module_level_counter(credit_out, ("events", "logged"))
    if module_credit_total is not None:
        module_data["credit_not_avail_delta_2m"] = _update_baseline(
            "__module__", "credit_not_avail_count", float(module_credit_total)
        )
    # FC2/log baselines (global-scope counters)
    fc2_frame_drops_delta_2m = _update_baseline("__fc2__", "frame_drops_total", fc2_frame_drops_total)
    fc2_zone_deny_delta_2m = _update_baseline("__fc2__", "zone_deny_total", fc2_zone_deny_total)
    fc2_input_frames_delta_2m = _update_baseline("__fc2__", "input_frames_total", fc2_input_frames_total)
    fc2_output_frames_delta_2m = _update_baseline("__fc2__", "output_frames_total", fc2_output_frames_total)
    fc2_input_bytes_delta_2m = _update_baseline("__fc2__", "input_bytes_total", fc2_input_bytes_total)
    fc2_output_bytes_delta_2m = _update_baseline("__fc2__", "output_bytes_total", fc2_output_bytes_total)
    fc2_syslog_events_delta_2m = _update_baseline("__fc2__", "syslog_events_total", fc2_syslog_events_total)
    fc2_vsan_changes_delta_2m = _update_baseline("__fc2__", "vsan_changes_total", fc2_vsan_changes_total)
    cfg_change_events_delta_2m = _update_baseline("__logs__", "cfg_change_events_total", cfg_change_events_total)
    if DEBUG_CLI:
        if obfl_data:
            summaries = []
            for p in ports:
                if p in obfl_data:
                    ev = obfl_data.get(p, {})
                    cnt = float(ev.get("event_count", 0.0))
                    dms = float(ev.get("delta_ms", 0.0))
                    if cnt > 0 or dms > 0:
                        summaries.append("{}(count={}, delta_ms={:.0f})".format(p, int(cnt), dms))
            if summaries:
                print("DEBUG_CLI: OBFL txwait events parsed: {}".format(", ".join(summaries)))
            else:
                print("DEBUG_CLI: OBFL txwait has no entries for monitored ports.")
        else:
            print("DEBUG_CLI: No OBFL txwait entries parsed.")

        if error_stats_data:
            err_summaries = []
            for p in ports:
                counters = error_stats_data.get(p, {})
                if not counters:
                    continue
                td = _counter_count(counters, ("TIMEOUT", "DROP"))
                cl = _counter_count(counters, ("CREDIT", "LOSS"))
                fd = _counter_count(counters, ("FRAME", "DROP"))
                if td > 0 or cl > 0 or fd > 0:
                    err_summaries.append("{}(timeout={}, credit_loss={}, frame_drop={})".format(
                        p, int(td), int(cl), int(fd)
                    ))
            if err_summaries:
                print("DEBUG_CLI: OBFL error-stats parsed: {}".format(", ".join(err_summaries)))
            else:
                print("DEBUG_CLI: OBFL error-stats has no entries for monitored ports.")
        else:
            print("DEBUG_CLI: OBFL error-stats has no rows for monitored ports (normal if no errors).")

    for ifname in ports:
        d = {"port": ifname}

        # ----------------------------
        # 1. show interface <ifname> counters
        # ----------------------------
        try:
            out = cli.cli("show interface {} counters".format(ifname))
        except Exception as e:
            print("Failed to collect counters for {}: {}".format(ifname, e))
            continue

        txwait_pct_1s = 0.0
        tx_b2b_zero_transitions = 0.0
        timeout_discards = 0.0
        output_bps = 0.0  # for link utilization
        crc_fcs_errors = 0.0
        invalid_transmission_words = 0.0
        encoding_errors = 0.0
        link_failures = 0.0
        link_reset_in = 0.0
        link_reset_out = 0.0
        input_frames = 0.0

        present_txwait = False
        present_b2b = False
        present_timeout = False
        present_output_rate = False
        present_crc = False
        present_enc = False
        present_link = False
        present_input_frames = False

        port_oper_state = "unknown"
        fc2_intf_state = {
            "fc2_state": "unknown",
            "mac_state": "unknown",
            "access_state": "unknown",
            "summary_state": "unknown",
        }
        try:
            intf_out = cli.cli("show interface {}".format(ifname))
            port_oper_state = _parse_port_oper_state(intf_out, ifname)
            fc2_intf_state = _parse_fc2_interface_state(intf_out, ifname)
        except Exception:
            pass
        fc2_intf_health = _state_to_health_score(fc2_intf_state.get("summary_state"))
        flap_stats = _parse_link_flap_events(flap_log_out, ifname)
        link_flap_total = float(flap_stats.get("count_total", 0.0))
        link_flap_delta_2m = _update_baseline(ifname, "link_flap_total", link_flap_total)
        link_flap_pattern = str(flap_stats.get("pattern", "none"))

        for raw_line in out.splitlines():
            line = raw_line.strip()

            value = _parse_output_bps(line)
            if value is not None:
                output_bps = value
                present_output_rate = True

            value = _parse_timeout_discards(line)
            if value is not None:
                timeout_discards = value
                present_timeout = True

            value = _parse_b2b_zero_transitions(line)
            if value is not None:
                tx_b2b_zero_transitions = value
                present_b2b = True

            value = _parse_txwait_pct_1s(line)
            if value is not None:
                txwait_pct_1s = value
                present_txwait = True

            value = _parse_crc_fcs_errors(line)
            if value is not None:
                crc_fcs_errors = value
                present_crc = True

            value = _parse_invalid_transmission_words(line)
            if value is not None:
                invalid_transmission_words = value
                present_enc = True

            value = _parse_encoding_errors(line)
            if value is not None:
                encoding_errors = value
                present_enc = True

            value = _parse_link_failures(line)
            if value is not None:
                link_failures = value
                present_link = True

            value = _parse_link_reset_in(line)
            if value is not None:
                link_reset_in = value
                present_link = True

            value = _parse_link_reset_out(line)
            if value is not None:
                link_reset_out = value
                present_link = True

            value = _parse_input_frames(line)
            if value is not None:
                input_frames = value
                present_input_frames = True

        # Workbook alignment (Sheet1 R64): BB-credit signal may be exposed under
        # dedicated bbcredit command on some NX-OS versions.
        if not present_b2b:
            try:
                bb_out = cli.cli("show interface {} bbcredit".format(ifname))
                for raw_line in bb_out.splitlines():
                    line = raw_line.strip()
                    value = _parse_b2b_zero_transitions(line)
                    if value is not None:
                        tx_b2b_zero_transitions = value
                        present_b2b = True
                        break
            except Exception:
                pass

        # ----------------------------
        # 2. Compute link_util_pct using speed from brief
        # ----------------------------
        speed_gbps = speed_map.get(ifname)
        present_speed = bool(speed_gbps)
        if speed_gbps and output_bps > 0:
            max_bps = speed_gbps * 1000000000.0
            link_tx_rate_pct = min(100.0, (output_bps / max_bps) * 100.0)
        else:
            link_tx_rate_pct = 0.0
        present_link_util = bool(present_speed and present_output_rate)

        # Raw parsed values (helpful for troubleshooting).
        d["_raw_speed_gbps"] = float(speed_gbps) if speed_gbps else 0.0
        d["_raw_output_bps"] = float(output_bps)
        d["_raw_txwait_pct_1s"] = float(txwait_pct_1s)
        d["_raw_tx_b2b_zero_transitions"] = float(tx_b2b_zero_transitions)
        d["_raw_timeout_discards"] = float(timeout_discards)
        d["_raw_crc_fcs_errors"] = float(crc_fcs_errors)
        d["_raw_invalid_transmission_words"] = float(invalid_transmission_words)
        d["_raw_encoding_errors"] = float(encoding_errors)
        d["_raw_link_failures"] = float(link_failures)
        d["_raw_link_reset_in"] = float(link_reset_in)
        d["_raw_link_reset_out"] = float(link_reset_out)
        d["_raw_input_frames"] = float(input_frames)
        d["_raw_port_oper_state"] = str(port_oper_state)
        d["_raw_fc2_subsystem_state"] = str(fc2_subsystem_state)
        d["_raw_fc2_intf_state"] = str(fc2_intf_state.get("summary_state", "unknown"))
        d["_raw_fc2_mac_table_count"] = float(fc2_mac_table_count)
        d["_raw_fc2_frame_drops_total"] = float(fc2_frame_drops_total)
        d["_raw_fc2_zone_deny_total"] = float(fc2_zone_deny_total)
        d["_raw_fc2_input_frames_total"] = float(fc2_input_frames_total)
        d["_raw_fc2_output_frames_total"] = float(fc2_output_frames_total)
        d["_raw_fc2_input_bytes_total"] = float(fc2_input_bytes_total)
        d["_raw_fc2_output_bytes_total"] = float(fc2_output_bytes_total)
        d["_raw_fc2_syslog_events_total"] = float(fc2_syslog_events_total)
        d["_raw_fc2_vsan_changes_total"] = float(fc2_vsan_changes_total)
        d["_raw_cfg_change_events_total"] = float(cfg_change_events_total)

        # ----------------------------
        # 3. Slowport / credit-not-available / OBFL
        # ----------------------------
        slowport = slowport_data.get(ifname, {})
        slowport_oper_delay_ms = float(slowport.get("oper_delay_ms", 0.0))
        slowport_event_count = float(slowport.get("event_count", 0.0))
        slowport_count_delta = _update_baseline(ifname, "slowport_event_count", slowport_event_count)
        present_slowport = bool(ifname in slowport_data)
        d["_raw_slowport_event_count"] = float(slowport_event_count)

        credit = credit_data.get(ifname, {})
        credit_event_count = float(credit.get("event_count", 0.0))
        credit_not_avail_delta = _update_baseline(ifname, "credit_not_avail_count", credit_event_count)
        present_credit = bool(ifname in credit_data)
        d["_raw_credit_event_count"] = float(credit_event_count)

        tx_b2b_zero_delta = _update_baseline(ifname, "tx_b2b_zero_transitions", tx_b2b_zero_transitions)
        timeout_discards_delta = _update_baseline(ifname, "timeout_discards", timeout_discards)
        crc_fcs_errors_delta = _update_baseline(ifname, "crc_fcs_errors", crc_fcs_errors)
        invalid_transmission_words_delta = _update_baseline(
            ifname, "invalid_transmission_words", invalid_transmission_words
        )
        encoding_errors_delta = _update_baseline(ifname, "encoding_errors", encoding_errors)
        link_failures_delta = _update_baseline(ifname, "link_failures", link_failures)
        link_reset_in_delta = _update_baseline(ifname, "link_reset_in", link_reset_in)
        link_reset_out_delta = _update_baseline(ifname, "link_reset_out", link_reset_out)
        input_frames_delta = _update_baseline(ifname, "input_frames", input_frames)

        obfl = obfl_data.get(ifname, {})
        obfl_txwait_delta_ms = float(obfl.get("delta_ms", 0.0))
        obfl_event_count = float(obfl.get("event_count", 0.0))
        d["_raw_obfl_txwait_delta_ms"] = float(obfl_txwait_delta_ms)
        d["_raw_obfl_event_count"] = float(obfl_event_count)

        err_stats = error_stats_data.get(ifname, {})
        err_timeout_drop_count = _counter_count(err_stats, ("TIMEOUT", "DROP"))
        err_credit_loss_count = _counter_count(err_stats, ("CREDIT", "LOSS"))
        err_frame_drop_count = _counter_count(err_stats, ("FRAME", "DROP"))
        err_timeout_drop_delta = _update_baseline(ifname, "obfl_timeout_drop_count", err_timeout_drop_count)
        err_credit_loss_delta = _update_baseline(ifname, "obfl_credit_loss_count", err_credit_loss_count)
        err_frame_drop_delta = _update_baseline(ifname, "obfl_frame_drop_count", err_frame_drop_count)
        d["_raw_err_timeout_drop_count"] = float(err_timeout_drop_count)
        d["_raw_err_credit_loss_count"] = float(err_credit_loss_count)
        d["_raw_err_frame_drop_count"] = float(err_frame_drop_count)

        # ----------------------------
        # 4. Update history
        # ----------------------------
        history = _get_history(ifname)
        history.append({
            "ts": time.time(),
            "txwait_pct_1s": txwait_pct_1s,
            "slowport_oper_delay_ms": slowport_oper_delay_ms,
            "slowport_count_delta": slowport_count_delta,
            "credit_not_avail_delta": credit_not_avail_delta,
            "tx_b2b_zero_delta": tx_b2b_zero_delta,
            "timeout_discards_delta": timeout_discards_delta,
            "crc_fcs_errors_delta": crc_fcs_errors_delta,
            "invalid_transmission_words_delta": invalid_transmission_words_delta,
            "encoding_errors_delta": encoding_errors_delta,
            "link_failures_delta": link_failures_delta,
            "link_reset_in_delta": link_reset_in_delta,
            "link_reset_out_delta": link_reset_out_delta,
            "input_frames_delta": input_frames_delta,
            "link_tx_rate_pct": link_tx_rate_pct,
            "obfl_txwait_delta_ms": obfl_txwait_delta_ms,
            "obfl_event_count": obfl_event_count,
            "obfl_timeout_drop_delta": err_timeout_drop_delta,
            "obfl_credit_loss_delta": err_credit_loss_delta,
            "obfl_frame_drop_delta": err_frame_drop_delta,
        })

        # ----------------------------
        # 5. Compute history-derived features
        # ----------------------------
        d["_history_len"] = int(len(history))
        txwait_vals = [h["txwait_pct_1s"] for h in history]
        util_vals = [h["link_tx_rate_pct"] for h in history]

        d["txwait_pct_1s"] = txwait_pct_1s
        d["txwait_pct_1s_slope_2m"] = _slope_per_min(txwait_vals, POLL_INTERVAL_SEC)
        d["txwait_std_2m"] = _std(txwait_vals)
        d["slowport_oper_delay_ms"] = slowport_oper_delay_ms
        d["slowport_count_delta_2m"] = sum(h["slowport_count_delta"] for h in history)
        d["credit_not_avail_delta_2m"] = sum(h["credit_not_avail_delta"] for h in history)
        d["tx_b2b_zero_delta_2m"] = sum(h["tx_b2b_zero_delta"] for h in history)
        d["timeout_discards_delta_2m"] = sum(h["timeout_discards_delta"] for h in history)
        util_mean = _mean(util_vals)
        util_p95 = _percentile(util_vals, 95.0)
        d["link_util_mean_2m"] = util_mean
        d["link_util_spikiness_2m"] = util_p95 - util_mean
        d["obfl_txwait_delta_ms_2m"] = sum(h["obfl_txwait_delta_ms"] for h in history)
        d["obfl_event_count_2m"] = sum(h["obfl_event_count"] for h in history)
        d["obfl_timeout_drop_delta_2m"] = sum(h["obfl_timeout_drop_delta"] for h in history)
        d["obfl_credit_loss_delta_2m"] = sum(h["obfl_credit_loss_delta"] for h in history)
        d["obfl_frame_drop_delta_2m"] = sum(h["obfl_frame_drop_delta"] for h in history)
        d["port_oper_state"] = str(port_oper_state)

        history_seconds = max(float(POLL_INTERVAL_SEC), float(max(1, len(history) - 1) * POLL_INTERVAL_SEC))
        history_hours = history_seconds / 3600.0 if history_seconds > 0 else (1.0 / 3600.0)

        crc_delta_2m = sum(h["crc_fcs_errors_delta"] for h in history)
        enc_delta_2m = sum(h["encoding_errors_delta"] for h in history)
        inv_delta_2m = sum(h["invalid_transmission_words_delta"] for h in history)
        link_fail_delta_2m = sum(h["link_failures_delta"] for h in history)
        link_rin_delta_2m = sum(h["link_reset_in_delta"] for h in history)
        link_rout_delta_2m = sum(h["link_reset_out_delta"] for h in history)
        input_frames_delta_2m = sum(h["input_frames_delta"] for h in history)

        if input_frames_delta_2m > 0:
            d["crc_error_rate_per_mf"] = (crc_delta_2m / input_frames_delta_2m) * 1000000.0
            d["encoding_invalid_rate_per_mf"] = ((enc_delta_2m + inv_delta_2m) / input_frames_delta_2m) * 1000000.0
        else:
            d["crc_error_rate_per_mf"] = 0.0
            d["encoding_invalid_rate_per_mf"] = 0.0

        d["link_instability_rate_per_hr"] = (
            (link_fail_delta_2m + link_rin_delta_2m + link_rout_delta_2m) / history_hours
        ) if history_hours > 0 else 0.0
        d["bb_credit_zero_rate"] = d["tx_b2b_zero_delta_2m"] / history_seconds
        d["timeout_discard_rate"] = d["timeout_discards_delta_2m"] / history_seconds

        # Runtime switch-wide context from Sheet1 R55-R58.
        d["runtime_used_port_count"] = float(runtime_used_port_count)
        d["used_port_count"] = float(runtime_used_port_count)
        d["runtime_port_utilization_pct"] = float(runtime_port_utilization_pct)
        d["port_util_ratio"] = float(runtime_port_utilization_pct)
        d["runtime_port_type_distribution"] = str(runtime_port_type_distribution)
        d["port_type_dist"] = str(runtime_port_type_distribution)
        d["runtime_port_type_f_count"] = float(runtime_port_type_f_count)
        d["runtime_port_type_e_count"] = float(runtime_port_type_e_count)
        d["runtime_port_type_te_count"] = float(runtime_port_type_te_count)
        d["runtime_port_type_np_count"] = float(runtime_port_type_np_count)
        d["runtime_ports_in_error_state"] = float(runtime_ports_in_error_state)
        d["ports_error_state"] = float(runtime_ports_in_error_state)

        # FC2/log signals from Sheet1 R69-R78 (best-effort collection).
        d["fc2_subsystem_state"] = str(fc2_subsystem_state)
        d["fc2_subhealth_score"] = float(fc2_subsystem_health)
        d["fc2_interface_state"] = str(fc2_intf_state.get("summary_state", "unknown"))
        d["fc2_interface_subhealth_score"] = float(fc2_intf_health)
        d["fc2_mac_table_count"] = float(fc2_mac_table_count)
        d["fc2_frame_drops"] = float(fc2_frame_drops_total)
        d["fc2_frame_drops_delta_2m"] = float(fc2_frame_drops_delta_2m)
        d["fc2_zone_deny_count"] = float(fc2_zone_deny_total)
        d["fc2_zone_deny_delta_2m"] = float(fc2_zone_deny_delta_2m)
        d["fc2_syslog_events"] = float(fc2_syslog_events_total)
        d["fc2_syslog_events_delta_2m"] = float(fc2_syslog_events_delta_2m)
        d["fc2_vsan_state_changes"] = float(fc2_vsan_changes_total)
        d["fc2_vsan_state_changes_delta_2m"] = float(fc2_vsan_changes_delta_2m)
        d["fc2_throughput_input_frames"] = float(fc2_input_frames_total)
        d["fc2_throughput_output_frames"] = float(fc2_output_frames_total)
        d["fc2_throughput_input_bytes"] = float(fc2_input_bytes_total)
        d["fc2_throughput_output_bytes"] = float(fc2_output_bytes_total)
        d["fc2_throughput_input_frames_delta_2m"] = float(fc2_input_frames_delta_2m)
        d["fc2_throughput_output_frames_delta_2m"] = float(fc2_output_frames_delta_2m)
        d["fc2_throughput_input_bytes_delta_2m"] = float(fc2_input_bytes_delta_2m)
        d["fc2_throughput_output_bytes_delta_2m"] = float(fc2_output_bytes_delta_2m)
        d["logs_config_change_events"] = float(cfg_change_events_total)
        d["logs_config_change_events_delta_2m"] = float(cfg_change_events_delta_2m)
        d["logs_link_flap_events"] = float(link_flap_total)
        d["logs_link_flap_events_delta_2m"] = float(link_flap_delta_2m)
        d["logs_link_flap_pattern"] = str(link_flap_pattern)

        # Parse-presence flags (for data-quality; zeros are valid when healthy).
        d["_present_txwait_pct_1s"] = bool(present_txwait)
        d["_present_link_util_mean_2m"] = bool(present_link_util)
        d["_present_slowport_oper_delay_ms"] = bool(present_slowport)
        d["_present_credit_not_avail_delta_2m"] = bool(present_credit)
        d["_present_tx_b2b_zero_delta_2m"] = bool(present_b2b)
        d["_present_timeout_discards_delta_2m"] = bool(present_timeout)

        if DEBUG_CLI:
            print(
                "DEBUG_CLI: {} parsed: txwait={} (present={}), util={} (present={}, speed_present={}), "
                "b2b_trans={} (present={}) b2b_d2m={}, timeout={} (present={}) timeout_d2m={}, "
                "slowport_present={} slowport_ms={} slowport_d2m={}, credit_present={} credit_d2m={}, "
                "crc={} enc={} inv={} link_fail={} lr_in={} lr_out={} in_frames={} state={}, "
                "obfl_txwait_d2m={}ms obfl_evt_d2m={}, err_to_d2m={} err_cl_d2m={} err_fd_d2m={}".format(
                    ifname,
                    txwait_pct_1s,
                    present_txwait,
                    link_tx_rate_pct,
                    present_link_util,
                    present_speed,
                    tx_b2b_zero_transitions,
                    present_b2b,
                    d.get("tx_b2b_zero_delta_2m", 0.0),
                    timeout_discards,
                    present_timeout,
                    d.get("timeout_discards_delta_2m", 0.0),
                    present_slowport,
                    slowport_oper_delay_ms,
                    d.get("slowport_count_delta_2m", 0.0),
                    present_credit,
                    d.get("credit_not_avail_delta_2m", 0.0),
                    crc_fcs_errors,
                    encoding_errors,
                    invalid_transmission_words,
                    link_failures,
                    link_reset_in,
                    link_reset_out,
                    input_frames,
                    port_oper_state,
                    obfl_txwait_delta_ms,
                    d.get("obfl_event_count_2m", 0.0),
                    d.get("obfl_timeout_drop_delta_2m", 0.0),
                    d.get("obfl_credit_loss_delta_2m", 0.0),
                    d.get("obfl_frame_drop_delta_2m", 0.0),
                )
            )
            print(
                "DEBUG_CLI: {} fc2/logs: fc2_sub={}({:.0f}) fc2_intf={}({:.0f}) "
                "mac={} drops_d2m={:.0f} zone_deny_d2m={:.0f} syslog_d2m={:.0f} "
                "vsan_d2m={:.0f} cfg_d2m={:.0f} flap_d2m={:.0f} flap_pattern={}".format(
                    ifname,
                    d.get("fc2_subsystem_state", "unknown"),
                    d.get("fc2_subhealth_score", 0.0),
                    d.get("fc2_interface_state", "unknown"),
                    d.get("fc2_interface_subhealth_score", 0.0),
                    d.get("fc2_mac_table_count", 0.0),
                    d.get("fc2_frame_drops_delta_2m", 0.0),
                    d.get("fc2_zone_deny_delta_2m", 0.0),
                    d.get("fc2_syslog_events_delta_2m", 0.0),
                    d.get("fc2_vsan_state_changes_delta_2m", 0.0),
                    d.get("logs_config_change_events_delta_2m", 0.0),
                    d.get("logs_link_flap_events_delta_2m", 0.0),
                    d.get("logs_link_flap_pattern", "none"),
                )
            )

        results.append(d)

    # DEV helper: fold module-level critical signals onto one forced port.
    # Useful on platforms where slowport/credit-not-available are module-scope only.
    if DEBUG_CLI and len(FORCE_PORTS) == 1 and results and module_data:
        try:
            per_port_data = {}
            for row in results:
                per_port_data[row.get("port")] = row
            on_switch_inference._dev_fold_module_signals_onto_port(
                module_data, per_port_data, FORCE_PORTS, DEBUG_CLI
            )
            results = [per_port_data.get(row.get("port"), row) for row in results]
        except Exception as e:
            if DEBUG_CLI:
                print("DEBUG_CLI: DEV_HELPER fold failed: {}".format(e))

    return results


# ============================================================
# Utility functions
# ============================================================

def _normalize_recommendation(text):
    """
    Light cleanup so we can safely put LLM output in syslog:
      - strip markdown / code fences
      - collapse whitespace
      - keep it reasonably short
    We are NOT changing the content/meaning, just formatting.
    """
    if not text:
        return ""

    for token in ["```", "`"]:
        text = text.replace(token, " ")

    text = " ".join(text.split())

    if len(text) > 220:
        text = text[:217] + "..."

    return text.strip()


def _nearest_horizon(sec):
    horizons = sorted(ALERT_PROFILE.keys())
    if not horizons:
        return 300
    try:
        s = int(sec)
    except Exception:
        return horizons[-1]
    for h in horizons:
        if s <= h:
            return h
    return horizons[-1]


def _get_alert_profile(horizon_sec, signal_type):
    horizon_key = _nearest_horizon(horizon_sec)
    per_h = ALERT_PROFILE.get(horizon_key, {})
    if signal_type in per_h:
        return horizon_key, per_h[signal_type]
    if "oversub" in per_h:
        return horizon_key, per_h["oversub"]
    return horizon_key, {"window": 3, "enter_k": 2, "clear_polls": 3, "clear_margin": 0.10, "critical_thr": 0.90}


def _append_vote(gate_key, vote_value, window_size):
    vals = ALERT_VOTE_HISTORY.get(gate_key, [])
    vals.append(1 if vote_value else 0)
    if len(vals) > int(window_size):
        vals = vals[-int(window_size):]
    ALERT_VOTE_HISTORY[gate_key] = vals
    return int(sum(vals)), len(vals)


def compute_port_health_score(
    port_oper_state,
    crc_error_rate_per_mf,
    encoding_invalid_rate_per_mf,
    link_instability_rate_per_hr,
    bb_credit_zero_rate,
    timeout_discard_rate,
    rx_margin_pct,
):
    """
    Per-port composite health score (0-100) aligned to Sheet1 R60-R67.

    Weighted sub-scores:
      state=30%, crc=20%, link=15%, bb_credit=15%, enc=10%, timeout=10%

    Rx margin multiplier:
      margin < 10% of alarm window -> 0.8x penalty
      Margin is normalized as % of (high_alarm - low_alarm) window
    """

    def _state_subscore(state):
        s = str(state or "").strip().lower()
        if s in ("up", "trunking"):
            return 100.0
        if s in ("err-disabled", "errdisabled", "isolated", "suspended"):
            return 10.0
        if s in ("down", "notconnect"):
            return 0.0
        return 50.0

    def _subscore_from_rate(value, warn, crit, severe=0.0):
        try:
            v = max(0.0, float(value))
        except Exception:
            v = 0.0
        if v <= 0.0:
            return 100.0
        if v <= warn:
            return 80.0
        if v <= crit:
            return 40.0
        return max(0.0, float(severe))

    state_sub = _state_subscore(port_oper_state)
    crc_sub = _subscore_from_rate(crc_error_rate_per_mf, warn=1.0, crit=100.0, severe=0.0)
    # Encoding/invalid typically leads CRC; keep slightly less aggressive than CRC.
    enc_sub = _subscore_from_rate(encoding_invalid_rate_per_mf, warn=1.0, crit=100.0, severe=15.0)
    # Sheet guidance: >1/hr unstable, >10/hr critical.
    link_sub = _subscore_from_rate(link_instability_rate_per_hr, warn=1.0, crit=10.0, severe=0.0)
    # Sheet guidance: >1/sec significant congestion.
    bb_sub = _subscore_from_rate(bb_credit_zero_rate, warn=1.0, crit=5.0, severe=10.0)
    # Sheet guidance: timeout discards >0 is critical.
    timeout_sub = 100.0 if float(timeout_discard_rate or 0.0) <= 0.0 else 0.0

    base_score = (
        0.30 * state_sub +
        0.20 * crc_sub +
        0.15 * link_sub +
        0.15 * bb_sub +
        0.10 * enc_sub +
        0.10 * timeout_sub
    )

    penalty = 1.0
    rx_label = "N/A"
    if rx_margin_pct is not None:
        try:
            margin = float(rx_margin_pct)
        except Exception:
            margin = None
        if margin is not None:
            if margin < 0.0:
                rx_label = "alarm"
            elif margin < 10.0:
                rx_label = "replace"
            elif margin < 25.0:
                rx_label = "aging"
            else:
                rx_label = "OK"
            if margin < 10.0:
                penalty = 0.80

    score = max(0.0, min(100.0, base_score * penalty))

    if score >= 90:
        grade = "A"
    elif score >= 75:
        grade = "B"
    elif score >= 55:
        grade = "C"
    elif score >= 30:
        grade = "D"
    else:
        grade = "F"

    subs = {
        "state": state_sub,
        "crc": crc_sub,
        "link": link_sub,
        "bb": bb_sub,
        "enc": enc_sub,
        "timeout": timeout_sub,
        "base": base_score,
    }
    return score, grade, subs, rx_label


def _deterministic_fallback_recommendation(action_hint, features):
    txwait = float(features.get("txwait_pct_1s", 0.0))
    link_util = float(features.get("link_util_mean_2m", 0.0))
    slowport = float(features.get("slowport_oper_delay_ms", 0.0))
    credit = float(features.get("credit_not_avail_delta_2m", 0.0))
    err_timeout = float(features.get("obfl_timeout_drop_delta_2m", 0.0))
    err_credit_loss = float(features.get("obfl_credit_loss_delta_2m", 0.0))

    if (
        "slow_drain" in str(action_hint).lower()
        or slowport >= 20.0
        or credit >= 3.0
        or txwait >= 20.0
        or err_timeout >= ERROR_STATS_TIMEOUT_DROP_DELTA_MIN
        or err_credit_loss >= ERROR_STATS_CREDIT_LOSS_DELTA_MIN
    ):
        return "Fallback: slow-drain indicators. Run show process creditmon slowport-monitor-events"
    if "oversub" in str(action_hint).lower() or link_util >= 75.0:
        return "Fallback: oversubscription indicators. Run show interface counters"
    return "Fallback: limited AI response. Run show logging onboard txwait"


def _post_ai_with_retries(payload):
    if requests is None:
        raise RuntimeError("requests module is unavailable")
    # Start local MCP/LLM server only when first AI request arrives.
    _ensure_llm_server_ready()
    _mark_llm_server_used()
    last_error = None
    attempts = int(max(0, AI_HTTP_RETRIES)) + 1
    for attempt in range(attempts):
        try:
            response = requests.post(
                AI_SERVER_URL,
                json=payload,
                timeout=AI_HTTP_TIMEOUT_SEC,
            )
            response.raise_for_status()
            return response
        except Exception as e:
            last_error = e
            if attempt >= attempts - 1:
                break
            wait_s = AI_HTTP_BACKOFF_SEC * (2 ** attempt)
            time.sleep(wait_s)
    raise last_error


def get_ai_recommendation(port, features, risk, action_hint, reason_hint):
    """
    Calls the llama-server with expert-context prompting.

    Returns cleaned LLM output when successful.
    On transport/HTTP failure, returns a deterministic fallback recommendation.
    """

    txwait = float(features.get("txwait_pct_1s", 0.0))
    txwait_slope = float(features.get("txwait_pct_1s_slope_2m", 0.0))
    txwait_std = float(features.get("txwait_std_2m", 0.0))
    slowport_ms = float(features.get("slowport_oper_delay_ms", 0.0))
    slowport_delta = float(features.get("slowport_count_delta_2m", 0.0))
    credit_delta = float(features.get("credit_not_avail_delta_2m", 0.0))
    txzero_delta = float(features.get("tx_b2b_zero_delta_2m", 0.0))
    tmo_disc_delta = float(features.get("timeout_discards_delta_2m", 0.0))
    link_util_mean = float(features.get("link_util_mean_2m", 0.0))
    link_util_spiky = float(features.get("link_util_spikiness_2m", 0.0))
    obfl_txwait_ms = float(features.get("obfl_txwait_delta_ms_2m", 0.0))
    obfl_event_count = float(features.get("obfl_event_count_2m", 0.0))
    obfl_timeout_drop = float(features.get("obfl_timeout_drop_delta_2m", 0.0))
    obfl_credit_loss = float(features.get("obfl_credit_loss_delta_2m", 0.0))
    obfl_frame_drop = float(features.get("obfl_frame_drop_delta_2m", 0.0))

    # Simple, relaxed instruction to make it easier for tiny models to follow
    system_instruction = (
        "You are a Senior Cisco MDS TAC engineer. "
        "Given Fibre Channel congestion counters for one port, "
        "reply with a short human-readable verdict and exactly one NX-OS CLI "
        "command to validate or troubleshoot. "
        "Example: 'Slow-drain suspected (high TxWait, low link-util). "
        "Run show process creditmon slowport-monitor-events'. "
        "Keep your answer under 40 words."
    )

    feature_text = (
        "Port {port} metrics: "
        "TxWait_1s={txwait:.1f}%, TxWaitSlope_2m={txwait_slope:.2f}%/min, "
        "TxWaitStd_2m={txwait_std:.2f}, "
        "SlowportDelay={slowport_ms:.1f}ms, SlowportDelta_2m={slowport_delta:.0f}, "
        "CreditNotAvailDelta_2m={credit_delta:.0f}, "
        "TxB2BZeroDelta_2m={txzero_delta:.0f}, "
        "TimeoutDiscardsDelta_2m={tmo_disc_delta:.0f}, "
        "LinkUtilMean_2m={link_util_mean:.1f}%, LinkUtilSpiky_2m={link_util_spiky:.1f}%, "
        "OBFL_TxWaitDelta_2m={obfl_txwait_ms:.0f}ms, OBFL_Events_2m={obfl_event_count:.0f}, "
        "OBFL_TimeoutDropDelta_2m={obfl_timeout_drop:.0f}, "
        "OBFL_CreditLossDelta_2m={obfl_credit_loss:.0f}, "
        "OBFL_FrameDropDelta_2m={obfl_frame_drop:.0f}, "
        "RiskScore={risk:.2f}, ActionHint={action_hint}, ReasonHint={reason_hint}."
    ).format(
        port=port,
        txwait=txwait,
        txwait_slope=txwait_slope,
        txwait_std=txwait_std,
        slowport_ms=slowport_ms,
        slowport_delta=slowport_delta,
        credit_delta=credit_delta,
        txzero_delta=txzero_delta,
        tmo_disc_delta=tmo_disc_delta,
        link_util_mean=link_util_mean,
        link_util_spiky=link_util_spiky,
        obfl_txwait_ms=obfl_txwait_ms,
        obfl_event_count=obfl_event_count,
        obfl_timeout_drop=obfl_timeout_drop,
        obfl_credit_loss=obfl_credit_loss,
        obfl_frame_drop=obfl_frame_drop,
        risk=risk,
        action_hint=action_hint,
        reason_hint=reason_hint,
    )

    # For your llama server (Content-only), a simple concatenated prompt works well
    prompt = system_instruction + "\n\n" + feature_text + "\n\nAnswer:"

    payload = {
        "prompt": prompt,
        "n_predict": 64,
        "temperature": 0.1,
        # Stop when the model seems "done" – you can tweak this
        "stop": ["\n\n"],
    }

    if DEBUG_LLM:
        print("\n===== LLM REQUEST BEGIN =====")
        print("Port: {}".format(port))
        print("PROMPT:")
        print(prompt)
        print("\nPAYLOAD JSON:")
        print(payload)
        print("===== LLM REQUEST END =====\n")

    try:
        response = _post_ai_with_retries(payload)

        if DEBUG_LLM:
            print("===== LLM RAW RESPONSE BEGIN =====")
            print("HTTP status: {}".format(response.status_code))
            try:
                print("response.text:")
                print(response.text)
            except Exception:
                pass
            print("===== LLM RAW RESPONSE END =====\n")

        data = response.json()
        raw = data.get("content") or data.get("response") or ""
        cleaned = _normalize_recommendation(raw)

        # We do NOT synthesize CATEGORY/VERDICT/CMD anymore.
        # Whatever the model said (cleaned) is what we return.
        if not cleaned:
            return "AI link returned empty response"

        return cleaned

    except Exception as e:
        if DEBUG_LLM:
            print("LLM call failed: {}".format(e))
        return _deterministic_fallback_recommendation(action_hint, features)


def get_mcp_enriched_info(port, signal_type, risk_score, action_hint, timeout_sec=None):
    """
    Query the MCP agent for enriched context from CDETS, Confluence, and MDS docs.

    This is called asynchronously after the main AI verdict, providing
    additional context like related bugs, wiki articles, and best practices.

    Returns a string with enriched info or empty string on failure/disabled.
    """
    if not MCP_QUERY_ENABLED:
        return ""
    if requests is None:
        if DEBUG_LLM:
            print("MCP query skipped: requests module unavailable")
        return ""
    _ensure_llm_server_ready()
    _mark_llm_server_used()

    # Build a targeted query based on the alert context
    query_parts = ["MDS port {} alert: signal={}, risk={:.2f}, action={}".format(
        port, signal_type, risk_score, action_hint
    )]

    if "slow" in str(signal_type).lower() or "slow" in str(action_hint).lower():
        query_parts.append("Search for MDS slow drain troubleshooting, TxWait congestion, creditmon")
    elif "oversub" in str(signal_type).lower() or "oversub" in str(action_hint).lower():
        query_parts.append("Search for MDS oversubscription, link utilization, ISL congestion")
    else:
        query_parts.append("Search for MDS FC port troubleshooting")

    query = ". ".join(query_parts)

    payload = {
        "query": query,
    }

    if DEBUG_LLM:
        print("\n===== MCP QUERY BEGIN =====")
        print("Query: {}".format(query))
        print("===== MCP QUERY END =====\n")

    try:
        req_timeout = MCP_QUERY_TIMEOUT_SEC if timeout_sec is None else float(timeout_sec)
        response = requests.post(
            MCP_AGENT_URL,
            json=payload,
            timeout=req_timeout,
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("answer", "")
        elapsed = data.get("elapsed_sec", 0)

        if DEBUG_LLM:
            print("===== MCP RESPONSE ({:.1f}s) =====".format(elapsed))
            print(answer[:500])
            print("===== MCP RESPONSE END =====\n")

        if answer:
            # Truncate for display
            return answer[:500] if len(answer) > 500 else answer
        return ""

    except Exception as e:
        if DEBUG_LLM:
            print("MCP query failed: {}".format(e))
        return ""


def get_mcp_enriched_info_with_budget(port, signal_type, risk_score, action_hint, budget_sec=None):
    """
    Run MCP lookup with a strict time budget so the monitor loop is never blocked
    by slow remote enrichment calls.
    """
    if not MCP_QUERY_ENABLED:
        return ""

    try:
        wait_sec = MCP_QUERY_BUDGET_SEC if budget_sec is None else float(budget_sec)
        if wait_sec <= 0:
            return ""

        holder = {"text": ""}

        def _worker():
            holder["text"] = get_mcp_enriched_info(
                port, signal_type, risk_score, action_hint, timeout_sec=wait_sec
            )

        th = threading.Thread(target=_worker)
        th.daemon = True
        th.start()
        th.join(wait_sec)
        if th.is_alive():
            if DEBUG_LLM:
                print("MCP query timed out after {}s budget".format(wait_sec))
            return ""
        return holder.get("text", "")
    except Exception as e:
        if DEBUG_LLM:
            print("MCP async wrapper failed: {}".format(e))
        return ""


# ============================================================
# Port status formatting (diagnostic + alert blocks)
# ============================================================


def health_label(port_state):
    """Return a one-word health status."""
    if port_state.get("alerting"):
        return "ALERT"
    gate_horizon = port_state.get("gate_horizon", 60)
    risk_key = "risk_next_{}s".format(gate_horizon)
    risk = port_state.get(risk_key, 0.0)
    if risk > 0.7:
        return "HIGH_RISK"
    if risk > 0.4:
        return "MEDIUM_RISK"
    return "OK"


def eta_label(port_state):
    """Return a short ETA label."""
    eta_sec = port_state.get("eta_sec")
    eta_reason = port_state.get("eta_reason", "unknown")
    if eta_sec is not None:
        return "{}s ({})".format(eta_sec, eta_reason)
    return "N/A"


def format_port_status(port_state, debug_cli=False):
    """Return a one-line status summary for a port + extended alert block when firing."""
    port = port_state.get("port", "unknown")
    sig = port_state.get("signal", "unknown")
    votes = port_state.get("votes", 0)
    vote_total = port_state.get("vote_total", 0)
    data_count = port_state.get("data_count", 0)
    expected_data = port_state.get("expected_data_count", EXPECTED_DATA_COUNT)
    dev_forced = bool(port_state.get("_dev_data_present", False))
    dev_tag = " dev-forced" if dev_forced else ""
    sig_score = port_state.get("{}_score".format(sig), 0.0)
    gate_horizon = port_state.get("gate_horizon", 60)
    risk_key = "risk_next_{}s".format(gate_horizon)
    risk = port_state.get(risk_key, 0.0)
    
    one_line = "Port {} | Status: {} (Risk_next_{}s: {:.2f}, {}={:.2f}, ETA {}, signal {}, votes {}/{}, data {}/{}{})".format(
        port, health_label(port_state), gate_horizon, risk, sig, sig_score,
        eta_label(port_state), sig, votes, vote_total, data_count, expected_data, dev_tag
    )

    if port_state.get("alerting"):
        lines = [one_line]
        enter_k = port_state.get("enter_k", 2)
        clear_polls = port_state.get("clear_polls", 3)
        lines.append(
            "    Gate: signal={}, votes {}/{}, enter_k {}, clear_streak {}/{}, fast_escalate {}{}".format(
                sig, votes, vote_total, enter_k,
                port_state.get("clear_streak", 0), clear_polls,
                port_state.get("fast_escalate", False), dev_tag
            )
        )

        critical_checks = port_state.get("critical_checks", {})
        missing = [k for k, v in critical_checks.items() if v in (None, 0, [], "") or v is False]
        if missing:
            lines.append("    DataMissing: {}".format(", ".join(missing)))

        txwait = port_state.get("txwait_pct_1s", 0.0)
        slope = port_state.get("txwait_pct_1s_slope_2m", 0.0)
        std = port_state.get("txwait_std_2m", 0.0)
        slowport = port_state.get("slowport_oper_delay_ms", 0.0)
        credit_na = port_state.get("credit_not_avail_delta_2m", 0)
        link_util = port_state.get("link_util_mean_2m", 0.0)
        obfl_txwait = port_state.get("obfl_txwait_delta_ms_2m", 0.0)
        err_timeout = port_state.get("obfl_timeout_drop_delta_2m", 0.0)
        err_credit = port_state.get("obfl_credit_loss_delta_2m", 0.0)
        
        lines.append(
            "    Metrics: TxWait={:.1%}, Slope={:.2%}/min, Std={:.2f}, Slowport={:.1f}ms, "
            "CreditNA_2m={}, ErrTO_2m={:.0f}, ErrCL_2m={:.0f}, LinkUtilMean={:.1%}, OBFL_TxWait_2m={:.0f}ms".format(
                txwait / 100.0 if txwait > 0 else 0,
                slope / 100.0,
                std,
                slowport,
                credit_na,
                err_timeout,
                err_credit,
                link_util / 100.0 if link_util > 0 else 0,
                obfl_txwait
            )
        )

        lines.append("    ACTION: {}".format(port_state.get("action", "")))

        ai_verdict = port_state.get("ai_verdict")
        if ai_verdict:
            lines.append("    AI VERDICT: {}".format(ai_verdict))

        return "\n".join(lines)
    else:
        return one_line


def _ensure_health_manager():
    """Create the health manager if it has not been initialized yet."""
    global HEALTH_MGR

    if HEALTH_MGR is None:
        try:
            HEALTH_MGR = on_switch_health_scorer.OnSwitchHealthManager(
                protocol_poll_sec=POLL_INTERVAL_SEC * HEALTH_PROTOCOL_CADENCE,
                sysres_poll_sec=POLL_INTERVAL_SEC * HEALTH_SYSRES_CADENCE,
            )
            health_status = HEALTH_MGR.get_status()
            print("HEALTH_INIT: protocol_logic={} sysres_logic={} sfp_logic={}".format(
                health_status.get("protocol_logic_loaded"),
                health_status.get("sysres_logic_loaded"),
                health_status.get("sfp_logic_loaded"),
            ))
        except Exception as e:
            print("HEALTH_INIT: failed to create OnSwitchHealthManager: {}".format(e))
            HEALTH_MGR = None

    return HEALTH_MGR


def _print_named_component_result(name, result):
    """Print a concise summary for a selected health component."""
    if not isinstance(result, dict):
        print("COMPONENT {}: no data".format(name))
        return

    if name == "protocol":
        print("COMPONENT protocol: risk={:.4f} health={:.4f} poll={} model_available={}".format(
            float(result.get("protocol_risk", 0.0)),
            float(result.get("protocol_health", 1.0)),
            int(result.get("poll_count", 0)),
            bool(result.get("model_available", False)),
        ))
        return

    if name == "system_resources":
        print("COMPONENT system_resources: risk={:.4f} health={:.4f} poll={} model_available={}".format(
            float(result.get("sysres_risk", 0.0)),
            float(result.get("sysres_health", 1.0)),
            int(result.get("poll_count", 0)),
            bool(result.get("model_available", False)),
        ))
        return

    if name == "sfp":
        print("COMPONENT sfp: risk={:.4f} health={:.4f} scored={} failing={} model_available={}".format(
            float(result.get("sfp_risk", 0.0)),
            float(result.get("sfp_health", 1.0)),
            int(result.get("n_scored", 0)),
            int(result.get("n_failing", 0)),
            bool(result.get("model_available", False)),
        ))
        if result.get("failing_ports"):
            print("  failing_ports={}".format(",".join(result.get("failing_ports", []))))
        return

    if name == "composite":
        print("COMPONENT composite: switch_health={:.4f} alert={} available={} missing={}".format(
            float(result.get("switch_health", 1.0)),
            str(result.get("alert_level", "healthy")),
            len(result.get("available_components", [])),
            len(result.get("missing_components", [])),
        ))
        contribs = result.get("component_contributions", {})
        if contribs:
            parts = []
            for comp in sorted(contribs.keys()):
                info = contribs[comp]
                parts.append("{}={:.4f}(w={:.3f})".format(
                    comp,
                    1.0 - float(info.get("risk", 0.0)),
                    float(info.get("rebalanced_weight", 0.0)),
                ))
            print("  contributions={}".format(", ".join(parts)))
        if result.get("missing_components"):
            print("  missing={}".format(",".join(result.get("missing_components", []))))
        return

    print("COMPONENT {}: {}".format(name, result))


def run_selected_component(component_name):
    """Run a single health component and return a process exit code."""
    component_name = _normalize_component_name(component_name)
    if component_name not in SUPPORTED_COMPONENTS:
        print("Unsupported component '{}'".format(component_name))
        _print_supported_components()
        return 2

    if component_name == "monitor":
        run_ai_logic()
        return 0

    mgr = _ensure_health_manager()
    if mgr is None:
        return 1

    if component_name == "protocol":
        _print_named_component_result("protocol", mgr.score_protocol_health())
        return 0

    if component_name == "system_resources":
        _print_named_component_result("system_resources", mgr.score_system_resources())
        return 0

    if component_name == "sfp":
        try:
            if not hasattr(mgr, "score_sfp_health"):
                print("ERROR: score_sfp_health() not available in on_switch_health_scorer.py")
                print("Redeploy on_switch_health_scorer.py alongside mds_ai_custom.py")
                return 1
            _print_named_component_result("sfp", mgr.score_sfp_health())
        except Exception as e:
            print("ERROR: sfp scoring failed: {}".format(e))
            return 1
        return 0

    if component_name == "composite":
        rc = 0
        for scorer_name, comp_name in (
            ("score_protocol_health", "protocol"),
            ("score_system_resources", "system_resources"),
            ("score_sfp_health", "sfp"),
        ):
            try:
                if not hasattr(mgr, scorer_name):
                    print("WARN: {}() not available in on_switch_health_scorer, skipping {}".format(scorer_name, comp_name))
                    continue
                _print_named_component_result(comp_name, getattr(mgr, scorer_name)())
            except Exception as e:
                print("ERROR: {} scoring failed: {}".format(comp_name, e))
                rc = 1
        try:
            _print_named_component_result("composite", mgr.compute_switch_health(port_risks=None))
        except Exception as e:
            print("ERROR: composite scoring failed: {}".format(e))
            rc = 1
        return rc

    return 2


def run_ai_logic():
    global HEALTH_CYCLE_COUNT, HEALTH_MGR, HEALTH_LAST_ALERT
    HEALTH_CYCLE_COUNT += 1

    print("\n" + "=" * 70)
    print("  MDS AI Monitor  |  Cycle {}  |  {}".format(HEALTH_CYCLE_COUNT, time.ctime()))
    print("  mock={}  debug_llm={}  debug_cli={}  raw_metrics={}".format(
        USE_MOCK_DATA, DEBUG_LLM, DEBUG_CLI, SHOW_RAW_METRICS
    ))
    _active_mocks = []
    if MOCK_PROTOCOL_SCENARIO:
        _active_mocks.append("protocol={}".format(MOCK_PROTOCOL_SCENARIO))
    if MOCK_SYSRES_SCENARIO:
        _active_mocks.append("sysres={}".format(MOCK_SYSRES_SCENARIO))
    if MOCK_SFP_SCENARIO:
        _active_mocks.append("sfp={}".format(MOCK_SFP_SCENARIO))
    if MOCK_FABRIC_SCENARIO:
        _active_mocks.append("fabric={}".format(MOCK_FABRIC_SCENARIO))
    if _active_mocks:
        print("  MOCK SCENARIOS: {}".format(", ".join(_active_mocks)))
    if DEBUG_LLM:
        print("  ai_url={}  mcp_url={}".format(AI_SERVER_URL, MCP_AGENT_URL))
        print("  llm_auto_start={}  llm_health_url={}  llm_idle_timeout={}s".format(
            LLM_SERVER_AUTO_START, LLM_SERVER_HEALTH_URL, LLM_SERVER_IDLE_TIMEOUT_SEC
        ))
        _cmd_preview = _llm_server_cmd_tokens()
        print("  llm_start_cmd={}".format(" ".join(_cmd_preview) if _cmd_preview else "N/A"))
    print("=" * 70)

    if DEBUG_CLI:
        try:
            st = on_switch_inference.get_model_status()
            print("DEBUG_MODELS: horizon_sec={}".format(st.get("horizon_sec")))
            print("DEBUG_MODELS: oversub_horizons={} slowdrain_horizons={}".format(
                st.get("oversub_horizons"), st.get("slowdrain_horizons")
            ))
            print("DEBUG_MODELS: thr_oversub_primary={:.3f} thr_slowdrain_primary={:.3f}".format(
                float(st.get("thr_oversub_primary", 0.0)), float(st.get("thr_slowdrain_primary", 0.0))
            ))
        except Exception as e:
            print("DEBUG_MODELS: unable to read model status ({})".format(e))

    # ---------- Health scoring: protocol & system resources ----------
    # Lazy-init the health manager on first cycle
    _ensure_health_manager()

    protocol_result = None
    sysres_result = None
    if HEALTH_MGR is not None:
        # Protocol health every HEALTH_PROTOCOL_CADENCE cycles (~120s)
        if HEALTH_CYCLE_COUNT % HEALTH_PROTOCOL_CADENCE == 1 or HEALTH_CYCLE_COUNT <= 1:
            try:
                # Inject mock failure features if --mock-protocol= was specified.
                # Live CLI data is still collected; injected features override/add to it.
                _proto_ext = {}
                if MOCK_PROTOCOL_SCENARIO and MOCK_PROTOCOL_SCENARIO in _MOCK_PROTOCOL_SCENARIOS:
                    _proto_ext.update(_MOCK_PROTOCOL_SCENARIOS[MOCK_PROTOCOL_SCENARIO])
                protocol_result = HEALTH_MGR.score_protocol_health(
                    extra_features=_proto_ext if _proto_ext else None
                )
                if protocol_result.get("warmup"):
                    print("HEALTH_PROTOCOL: warmup (poll {}, collecting baseline)".format(
                        protocol_result.get("poll_count", 0)))
                else:
                    _ph = protocol_result.get("protocol_health", 1.0)
                    print("HEALTH_PROTOCOL: risk={:.4f} health={:.4f} ml={:.4f} rule={:.4f} poll={}{}".format(
                        protocol_result.get("protocol_risk", 0.0),
                        _ph,
                        protocol_result.get("ml_risk", 0.0),
                        protocol_result.get("rule_risk", 0.0),
                        protocol_result.get("poll_count", 0),
                        " (model N/A)" if not protocol_result.get("model_available") else "",
                    ))
                    # When health is degraded, show which signals are driving the score
                    if _ph < 0.7:
                        _sigs = protocol_result.get("top_signals", [])
                        if _sigs:
                            print("  PROTOCOL_SIGNALS (top contributing):")
                            for _norm, _feat, _val, _thr in _sigs[:8]:
                                _pct = int(min(100, _norm * 100))
                                _bar = '#' * min(20, int(_norm * 20))
                                print("    {:<42s} = {:>8.1f}  (severe>{})  [{:<20s}] {:3d}%".format(
                                    _feat, _val, _thr, _bar, _pct))
            except Exception as e:
                print("HEALTH_PROTOCOL: collection failed: {}".format(e))

        # System resources every HEALTH_SYSRES_CADENCE cycles (~60s)
        if HEALTH_CYCLE_COUNT % HEALTH_SYSRES_CADENCE == 1 or HEALTH_CYCLE_COUNT <= 1:
            try:
                _sysres_ext = None
                if MOCK_SYSRES_SCENARIO and MOCK_SYSRES_SCENARIO in _MOCK_SYSRES_SCENARIOS:
                    _sysres_ext = dict(_MOCK_SYSRES_SCENARIOS[MOCK_SYSRES_SCENARIO])
                sysres_result = HEALTH_MGR.score_system_resources(extra_overrides=_sysres_ext)
                _sr_risk = sysres_result.get("sysres_risk", 0.0)
                _sr_health = sysres_result.get("sysres_health", 1.0)
                if _sr_health < 0.7 or MOCK_SYSRES_SCENARIO or DEBUG_CLI:
                    print("HEALTH_SYSRES: risk={:.4f} health={:.4f} poll={}{}".format(
                        _sr_risk, _sr_health,
                        sysres_result.get("poll_count", 0),
                        " (model N/A)" if not sysres_result.get("model_available") else "",
                    ))
                    # Show key resource metrics when degraded
                    if _sr_health < 0.7:
                        _raw = sysres_result.get("raw_features", {})
                        _cpu = _raw.get("mds_cpu_total_used_pct")
                        _mem = _raw.get("mds_mem_used_pct")
                        _load = _raw.get("mds_load_avg_1m")
                        _faults = _raw.get("mds_proc_faults_24h")
                        _sustained = _raw.get("mds_cpu_sustained_high_10m_final")
                        _parts = []
                        if _cpu is not None: _parts.append("CPU={:.1f}%".format(float(_cpu)))
                        if _mem is not None: _parts.append("Mem={:.1f}%".format(float(_mem)))
                        if _load is not None: _parts.append("Load={:.1f}".format(float(_load)))
                        if _faults and float(_faults) > 0: _parts.append("Faults24h={:.0f}".format(float(_faults)))
                        if _sustained and float(_sustained) > 0.3: _parts.append("Sustained={:.0f}%".format(float(_sustained) * 100))
                        if _parts:
                            print("  SYSRES_DETAIL: {}".format("  ".join(_parts)))
            except Exception as e:
                print("HEALTH_SYSRES: collection failed: {}".format(e))

        # SFP transceiver health every HEALTH_SFP_CADENCE cycles (~300s)
        if HEALTH_CYCLE_COUNT % HEALTH_SFP_CADENCE == 1 or HEALTH_CYCLE_COUNT <= 1:
            try:
                _sfp_mock_list = None
                if MOCK_SFP_SCENARIO and MOCK_SFP_SCENARIO in _MOCK_SFP_SCENARIOS:
                    _sfp_mock_list = [dict(s) for s in _MOCK_SFP_SCENARIOS[MOCK_SFP_SCENARIO]]
                sfp_result = HEALTH_MGR.score_sfp_health(mock_sfps=_sfp_mock_list)
                _sfp_risk = sfp_result.get("sfp_risk", 0.0)
                _sfp_health = sfp_result.get("sfp_health", 1.0)
                if _sfp_health < 0.7 or MOCK_SFP_SCENARIO or DEBUG_CLI:
                    print("HEALTH_SFP: risk={:.4f} health={:.4f} scored={} failing={}{}".format(
                        _sfp_risk, _sfp_health,
                        sfp_result.get("n_scored", 0),
                        sfp_result.get("n_failing", 0),
                        " failing_ports=" + str(sfp_result.get("failing_ports", []))
                        if sfp_result.get("n_failing", 0) > 0 else "",
                    ))
                    # Show per-port breakdown for failing ports
                    _sfp_pr = sfp_result.get("port_risks", {})
                    if _sfp_pr and sfp_result.get("n_failing", 0) > 0:
                        for _sp, _sd in sorted(_sfp_pr.items(), key=lambda kv: kv[1].get("sfp_risk", 0), reverse=True):
                            _sr = _sd.get("sfp_risk", 0.0)
                            if _sr < 0.3:
                                continue
                            _margin = _sd.get("rx_margin")
                            _margin_txt = "Rx margin={:.1f}%".format(float(_margin)) if _margin is not None else "Rx margin=N/A"
                            print("    {:<10s}  risk={:.3f}  {}".format(_sp, _sr, _margin_txt))
            except Exception as e:
                print("HEALTH_SFP: collection failed: {}".format(e))

    # Data source selection (independent from health-manager availability)
    _inactive_ports = []  # non-active FC ports (down/init/sfpAbsent/etc.)
    _intf_brief_output = ""
    if USE_MOCK_DATA:
        ports = get_mock_query_data()
    else:
        if FORCE_PORTS:
            fc_ports = FORCE_PORTS
            _, speed_map, _inactive_ports, _intf_brief_output = discover_fc_ports_with_speed()  # still need speeds for oversub scoring
            if not speed_map:
                print("FORCE_PORTS active: {} (speed discovery unavailable; oversubscription scoring suppressed)".format(", ".join(fc_ports)))
            else:
                print("FORCE_PORTS active: {}".format(", ".join(fc_ports)))
        else:
            fc_ports, speed_map, _inactive_ports, _intf_brief_output = discover_fc_ports_with_speed()
        if not fc_ports:
            if not _inactive_ports:
                print("No FC ports found to monitor.")
                _llm_server_idle_maintenance()
                return
            print("No active FC ports (up/trunking). Showing all {} non-active ports.".format(len(_inactive_ports)))
            ports = []
        else:
            ports = get_live_query_data(fc_ports, speed_map, intf_brief_output=_intf_brief_output)

    # Pre-fetch per-port SFP risks once for this cycle (empty if not yet polled)
    _sfp_port_risks = HEALTH_MGR.get_sfp_port_risks() if HEALTH_MGR is not None else {}

    # Cache inference results keyed by port name to avoid re-scoring in composite section.
    _inference_cache = {}

    for port in ports:
        ifname = port.get("port", "unknown")

        try:
            # ---------- Switch-side metrics (history-derived) ----------
            txwait_pct_1s = float(port.get("txwait_pct_1s", 0.0))
            txwait_pct_1s_slope_2m = float(port.get("txwait_pct_1s_slope_2m", 0.0))
            txwait_std_2m = float(port.get("txwait_std_2m", 0.0))
            slowport_oper_delay_ms = float(port.get("slowport_oper_delay_ms", 0.0))
            slowport_count_delta_2m = float(port.get("slowport_count_delta_2m", 0.0))
            credit_not_avail_delta_2m = float(port.get("credit_not_avail_delta_2m", 0.0))
            tx_b2b_zero_delta_2m = float(port.get("tx_b2b_zero_delta_2m", 0.0))
            timeout_discards_delta_2m = float(port.get("timeout_discards_delta_2m", 0.0))
            link_util_mean_2m = float(port.get("link_util_mean_2m", 0.0))
            link_util_spikiness_2m = float(port.get("link_util_spikiness_2m", 0.0))
            obfl_txwait_delta_ms_2m = float(port.get("obfl_txwait_delta_ms_2m", 0.0))
            obfl_event_count_2m = float(port.get("obfl_event_count_2m", 0.0))
            obfl_timeout_drop_delta_2m = float(port.get("obfl_timeout_drop_delta_2m", 0.0))
            obfl_credit_loss_delta_2m = float(port.get("obfl_credit_loss_delta_2m", 0.0))
            obfl_frame_drop_delta_2m = float(port.get("obfl_frame_drop_delta_2m", 0.0))
            port_oper_state = str(port.get("port_oper_state", "unknown"))
            crc_error_rate_per_mf = float(port.get("crc_error_rate_per_mf", 0.0))
            encoding_invalid_rate_per_mf = float(port.get("encoding_invalid_rate_per_mf", 0.0))
            link_instability_rate_per_hr = float(port.get("link_instability_rate_per_hr", 0.0))
            bb_credit_zero_rate = float(port.get("bb_credit_zero_rate", 0.0))
            timeout_discard_rate = float(port.get("timeout_discard_rate", 0.0))
            fc2_subsystem_state = str(port.get("fc2_subsystem_state", "unknown"))
            fc2_subhealth_score = float(port.get("fc2_subhealth_score", 50.0))
            fc2_interface_state = str(port.get("fc2_interface_state", "unknown"))
            fc2_interface_subhealth_score = float(port.get("fc2_interface_subhealth_score", 50.0))
            fc2_frame_drops_delta_2m = float(port.get("fc2_frame_drops_delta_2m", 0.0))
            fc2_zone_deny_delta_2m = float(port.get("fc2_zone_deny_delta_2m", 0.0))
            logs_config_change_events_delta_2m = float(port.get("logs_config_change_events_delta_2m", 0.0))
            logs_link_flap_pattern = str(port.get("logs_link_flap_pattern", "none"))

            if SHOW_RAW_METRICS:
                print(
                    "RAW {}: txwait={:.1f}% slope={:.2f}%/min std={:.2f} util={:.1f}% spiky={:.1f} "
                    "out_bps={:.0f} speed_gbps={:.1f} "
                    "b2b_zero_total={:.0f} b2b_zero_d2m={:.0f} "
                    "timeout_total={:.0f} timeout_d2m={:.0f} "
                    "slowport_ms={:.1f} slowport_cnt={:.0f} slowport_d2m={:.0f} "
                    "credit_cnt={:.0f} credit_d2m={:.0f} "
                    "obfl_txwait_d2m={:.0f}ms obfl_evt_d2m={:.0f} "
                    "err_to_cnt={:.0f} err_to_d2m={:.0f} err_cl_cnt={:.0f} err_cl_d2m={:.0f} err_fd_cnt={:.0f} err_fd_d2m={:.0f}".format(
                        ifname,
                        txwait_pct_1s,
                        txwait_pct_1s_slope_2m,
                        txwait_std_2m,
                        link_util_mean_2m,
                        link_util_spikiness_2m,
                        float(port.get("_raw_output_bps", 0.0)),
                        float(port.get("_raw_speed_gbps", 0.0)),
                        float(port.get("_raw_tx_b2b_zero_transitions", 0.0)),
                        tx_b2b_zero_delta_2m,
                        float(port.get("_raw_timeout_discards", 0.0)),
                        timeout_discards_delta_2m,
                        slowport_oper_delay_ms,
                        float(port.get("_raw_slowport_event_count", 0.0)),
                        slowport_count_delta_2m,
                        float(port.get("_raw_credit_event_count", 0.0)),
                        credit_not_avail_delta_2m,
                        obfl_txwait_delta_ms_2m,
                        obfl_event_count_2m,
                        float(port.get("_raw_err_timeout_drop_count", 0.0)),
                        obfl_timeout_drop_delta_2m,
                        float(port.get("_raw_err_credit_loss_count", 0.0)),
                        obfl_credit_loss_delta_2m,
                        float(port.get("_raw_err_frame_drop_count", 0.0)),
                        obfl_frame_drop_delta_2m,
                    )
                )

            features_dict = {
                "txwait_pct_1s": txwait_pct_1s,
                "txwait_pct_1s_slope_2m": txwait_pct_1s_slope_2m,
                "txwait_std_2m": txwait_std_2m,
                "slowport_oper_delay_ms": slowport_oper_delay_ms,
                "slowport_count_delta_2m": slowport_count_delta_2m,
                "credit_not_avail_delta_2m": credit_not_avail_delta_2m,
                "tx_b2b_zero_delta_2m": tx_b2b_zero_delta_2m,
                "timeout_discards_delta_2m": timeout_discards_delta_2m,
                "link_util_mean_2m": link_util_mean_2m,
                "link_util_spikiness_2m": link_util_spikiness_2m,
                "obfl_txwait_delta_ms_2m": obfl_txwait_delta_ms_2m,
                "obfl_event_count_2m": obfl_event_count_2m,
                "obfl_timeout_drop_delta_2m": obfl_timeout_drop_delta_2m,
                "obfl_credit_loss_delta_2m": obfl_credit_loss_delta_2m,
                "obfl_frame_drop_delta_2m": obfl_frame_drop_delta_2m,
                "_history_len": int(port.get("_history_len", 0)),
                "_present_txwait_pct_1s": bool(port.get("_present_txwait_pct_1s", False)),
                "_present_link_util_mean_2m": bool(port.get("_present_link_util_mean_2m", False)),
                "_present_slowport_oper_delay_ms": bool(port.get("_present_slowport_oper_delay_ms", False)),
                "_present_credit_not_avail_delta_2m": bool(port.get("_present_credit_not_avail_delta_2m", False)),
                "_present_tx_b2b_zero_delta_2m": bool(port.get("_present_tx_b2b_zero_delta_2m", False)),
                "_present_timeout_discards_delta_2m": bool(port.get("_present_timeout_discards_delta_2m", False)),
                "_dev_data_present": bool(port.get("_dev_data_present", False)),
            }

            # ---------- Step 1: Statistical inference (local model) ----------
            inference = on_switch_inference.score_port(features_dict)
            _inference_cache[ifname] = inference
            p_oversub = float(inference.get("p_oversub", 0.0))
            p_slowdrain = float(inference.get("p_slowdrain", 0.0))
            horizon_sec = int(inference.get("horizon_sec", 0))
            eta_sec = inference.get("eta_sec", None)
            eta_reason = inference.get("eta_reason", "")
            action = inference.get("action", "HEALTHY")
            scores_by_horizon = inference.get("scores_by_horizon", {})
            data_quality = inference.get("data_quality", {})
            insufficient_data = bool(data_quality.get("insufficient_data", False))
            critical_nonmissing = int(data_quality.get("critical_nonmissing", 0))
            critical_required = int(data_quality.get("critical_required", 0))
            critical_missing = data_quality.get("critical_missing", []) or []
            dev_forced_data_present = bool(data_quality.get("dev_forced_data_present", False))

            gate_horizon = int(eta_sec) if eta_sec is not None else int(horizon_sec)
            active_scores = scores_by_horizon.get(gate_horizon)
            if active_scores is None:
                active_scores = scores_by_horizon.get(int(horizon_sec), {})

            active_p_oversub = float(active_scores.get("p_oversub", p_oversub))
            active_p_slowdrain = float(active_scores.get("p_slowdrain", p_slowdrain))
            thr_over = float(active_scores.get("thr_oversub", getattr(on_switch_inference, "THR_OVERSUB", 0.6)))
            thr_slow = float(active_scores.get("thr_slowdrain", getattr(on_switch_inference, "THR_SLOWDRAIN", 0.6)))

            # --- Per-port composite health score (Sheet1 R60-R67 weighted formula) ---
            _port_sfp = _sfp_port_risks.get(ifname, {})
            _port_rx_margin = _port_sfp.get("rx_margin")   # float percentage or None
            _port_health_score, _port_grade, _port_subs, _port_rx_label = compute_port_health_score(
                port_oper_state=port_oper_state,
                crc_error_rate_per_mf=crc_error_rate_per_mf,
                encoding_invalid_rate_per_mf=encoding_invalid_rate_per_mf,
                link_instability_rate_per_hr=link_instability_rate_per_hr,
                bb_credit_zero_rate=bb_credit_zero_rate,
                timeout_discard_rate=timeout_discard_rate,
                rx_margin_pct=_port_rx_margin,
            )
            if _port_rx_margin is not None:
                _rx_display = "{:.1f}%[{}]".format(_port_rx_margin, _port_rx_label)
            else:
                _rx_display = "N/A"

            if eta_reason in ("oversub", "slowdrain"):
                signal_type = eta_reason
            elif active_p_slowdrain >= active_p_oversub:
                signal_type = "slowdrain"
            else:
                signal_type = "oversub"

            gate_horizon, gate_profile = _get_alert_profile(gate_horizon, signal_type)
            window_size = int(gate_profile.get("window", 3))
            enter_k = int(gate_profile.get("enter_k", 2))
            clear_polls = int(gate_profile.get("clear_polls", 3))
            clear_margin = float(gate_profile.get("clear_margin", 0.10))
            critical_thr = float(gate_profile.get("critical_thr", 0.90))

            signal_score = active_p_slowdrain if signal_type == "slowdrain" else active_p_oversub
            signal_thr = thr_slow if signal_type == "slowdrain" else thr_over
            clear_thr = max(0.05, signal_thr - clear_margin)
            if insufficient_data:
                # Do not accumulate alert votes from sparse / module-level-only signals.
                enter_hit = False
                clear_hit = False
            else:
                enter_hit = signal_score >= signal_thr
                clear_hit = signal_score >= clear_thr

            gate_key = "{}|{}|{}".format(ifname, signal_type, gate_horizon)
            if insufficient_data:
                ALERT_VOTE_HISTORY[gate_key] = []
                enter_votes, vote_len = 0, 0
            else:
                enter_votes, vote_len = _append_vote(gate_key, enter_hit, window_size)

            fast_escalate = (
                not insufficient_data
                and signal_score >= max(critical_thr, ALERT_FAST_SCORE_MIN)
                and txwait_pct_1s_slope_2m >= ALERT_FAST_SLOPE_MIN
            )

            error_stats_escalate = (
                not insufficient_data
                and (
                    obfl_timeout_drop_delta_2m >= ERROR_STATS_TIMEOUT_DROP_DELTA_MIN
                    or obfl_credit_loss_delta_2m >= ERROR_STATS_CREDIT_LOSS_DELTA_MIN
                    or obfl_frame_drop_delta_2m >= ERROR_STATS_FRAME_DROP_DELTA_MIN
                )
                and (
                    txwait_pct_1s >= 5.0
                    or slowport_oper_delay_ms >= 10.0
                    or credit_not_avail_delta_2m >= 1.0
                    or obfl_txwait_delta_ms_2m >= 100.0
                )
            )

            prev_state = LAST_STATE.get(ifname, "healthy")
            clear_streak = int(ALERT_CLEAR_STREAK.get(gate_key, 0))
            if prev_state == "suspect":
                if clear_hit or error_stats_escalate:
                    clear_streak = 0
                    state = "suspect"
                else:
                    clear_streak += 1
                    state = "healthy" if clear_streak >= clear_polls else "suspect"
            else:
                clear_streak = 0
                state = "suspect" if (fast_escalate or error_stats_escalate or enter_votes >= enter_k) else "healthy"
            ALERT_CLEAR_STREAK[gate_key] = clear_streak

            risk_score = max(active_p_oversub, active_p_slowdrain)

            if state == "suspect":
                # ---------- Step 2: Generative AI reasoning (remote llama server) ----------
                if insufficient_data:
                    recommendation = (
                        "Insufficient per-port signals; defer AI call. "
                        "Run show interface {} counters".format(ifname)
                    )
                else:
                    reason_hint = "rule-based+error-stats" if error_stats_escalate else "rule-based"
                    recommendation = get_ai_recommendation(ifname, features_dict, risk_score, action, reason_hint)

                eta_text = "unknown"
                try:
                    if eta_sec is None:
                        eta_text = ">{}s".format(horizon_sec)
                    else:
                        eta_text = "<={}s ({})".format(int(eta_sec), eta_reason)
                except Exception:
                    eta_text = "unknown"

                eta_by = ""
                try:
                    if eta_sec is not None:
                        eta_by = " by {}".format(time.ctime(time.time() + int(eta_sec)))
                except Exception:
                    eta_by = ""

                _alert_hdr = "---- [!] ALERT: {} ".format(ifname)
                print("\n  " + _alert_hdr + "-" * max(0, 66 - len(_alert_hdr)))
                print("      Risk({}s):  {:.2f}  |  oversub={:.2f}  slowdrain={:.2f}".format(
                    gate_horizon, risk_score, active_p_oversub, active_p_slowdrain))
                print("      ETA:        {}".format(eta_text + eta_by))
                print("      PortHealth: {:.0f}/100 [{}]  (St:{:.0f} CRC:{:.0f} Link:{:.0f} BB0:{:.0f} Enc:{:.0f} TO:{:.0f} Rx:{})".format(
                    _port_health_score, _port_grade,
                    _port_subs.get("state", 0.0),
                    _port_subs.get("crc", 0.0),
                    _port_subs.get("link", 0.0),
                    _port_subs.get("bb", 0.0),
                    _port_subs.get("enc", 0.0),
                    _port_subs.get("timeout", 0.0),
                    _rx_display))
                print(
                    "      Gate:       sig={}  votes={}/{}  k={}  clear={}/{}  fast={}  data={}/{}{}{}".format(
                        signal_type,
                        enter_votes,
                        vote_len,
                        enter_k,
                        clear_streak,
                        clear_polls,
                        "yes" if (fast_escalate or error_stats_escalate) else "no",
                        critical_nonmissing,
                        critical_required,
                        " (insufficient)" if insufficient_data else "",
                        " (dev-forced)" if dev_forced_data_present else "",
                    )
                )
                if DEBUG_CLI and critical_missing:
                    print("      DataMiss:   {}".format(", ".join(critical_missing)))
                print(
                    "      Metrics:    TxWait={:.1f}%  Slope={:.2f}%/min  Std={:.2f}  Slowport={:.1f}ms".format(
                        txwait_pct_1s,
                        txwait_pct_1s_slope_2m,
                        txwait_std_2m,
                        slowport_oper_delay_ms,
                    )
                )
                print(
                    "                  CreditNA={:.0f}  ErrTO={:.0f}  ErrCL={:.0f}  LinkUtil={:.1f}%  OBFL_TxWait={:.0f}ms".format(
                        credit_not_avail_delta_2m,
                        obfl_timeout_drop_delta_2m,
                        obfl_credit_loss_delta_2m,
                        link_util_mean_2m,
                        obfl_txwait_delta_ms_2m,
                    )
                )
                print(
                    "      FC2/Logs:   FC2Sub={}({:.0f})  FC2Intf={}({:.0f})  "
                    "DropsΔ={:.0f}  ZoneDenyΔ={:.0f}  CfgΔ={:.0f}  Flap={}".format(
                        fc2_subsystem_state,
                        fc2_subhealth_score,
                        fc2_interface_state,
                        fc2_interface_subhealth_score,
                        fc2_frame_drops_delta_2m,
                        fc2_zone_deny_delta_2m,
                        logs_config_change_events_delta_2m,
                        logs_link_flap_pattern,
                    )
                )
                print("      ACTION:     {}".format(action))
                print("      AI VERDICT: {}".format(recommendation))

                # MCP-enriched context (CDETS bugs, Confluence articles)
                # Only on state transition to avoid repeated slow queries
                if prev_state != "suspect" and MCP_QUERY_ENABLED:
                    mcp_info = get_mcp_enriched_info_with_budget(
                        ifname, signal_type, risk_score, action
                    )
                    if mcp_info:
                        print("      MCP CONTEXT: {}".format(mcp_info.replace("\n", "\n                   ")))

                print("  " + "-" * 66)

                # Syslog only on state change to suspect
                if prev_state != "suspect":
                    short_rec = recommendation.replace('"', "'")[:160]
                    log_msg = (
                        "AI_MONITOR: {} (Risk_next_{}s {:.2f}, oversub {:.2f}, slowdrain {:.2f}, ETA {}, signal {}). "
                        "Action={}. {}".format(
                            ifname,
                            gate_horizon,
                            risk_score,
                            active_p_oversub,
                            active_p_slowdrain,
                            eta_text,
                            signal_type,
                            action,
                            short_rec,
                        )
                    )
                    cli.cli('send log 2 "{}"'.format(log_msg))

            else:
                eta_text = ">{}s".format(horizon_sec)
                try:
                    if eta_sec is not None:
                        eta_text = "<={}s ({})".format(int(eta_sec), eta_reason)
                except Exception:
                    pass

                eta_by = ""
                try:
                    if eta_sec is not None:
                        eta_by = " by {}".format(time.ctime(time.time() + int(eta_sec)))
                except Exception:
                    eta_by = ""

                print(
                    "  {:<10s} HEALTHY  Risk({}s):{:.2f} (os={:.2f} sd={:.2f})"
                    "  ETA {}  sig={}  v={}/{}  data={}/{}{}\n"
                    "              Health: {:.0f}/100 [{}] (St:{:.0f} CRC:{:.0f} Link:{:.0f} BB0:{:.0f} Enc:{:.0f} TO:{:.0f} Rx:{})\n"
                    "              FC2/Logs: FC2Sub={}({:.0f}) FC2Intf={}({:.0f}) DropsΔ={:.0f} ZoneDenyΔ={:.0f} CfgΔ={:.0f} Flap={}{}".format(
                        ifname,
                        gate_horizon,
                        risk_score,
                        active_p_oversub,
                        active_p_slowdrain,
                        eta_text,
                        signal_type,
                        enter_votes,
                        vote_len,
                        critical_nonmissing,
                        critical_required,
                        " dev-forced" if dev_forced_data_present else "",
                        _port_health_score,
                        _port_grade,
                        _port_subs.get("state", 0.0),
                        _port_subs.get("crc", 0.0),
                        _port_subs.get("link", 0.0),
                        _port_subs.get("bb", 0.0),
                        _port_subs.get("enc", 0.0),
                        _port_subs.get("timeout", 0.0),
                        _rx_display,
                        fc2_subsystem_state,
                        fc2_subhealth_score,
                        fc2_interface_state,
                        fc2_interface_subhealth_score,
                        fc2_frame_drops_delta_2m,
                        fc2_zone_deny_delta_2m,
                        logs_config_change_events_delta_2m,
                        logs_link_flap_pattern,
                        "  ** INSUFFICIENT **" if insufficient_data else "",
                    )
                )
                if DEBUG_CLI and insufficient_data and critical_missing:
                    print("      DataMiss:   {}".format(", ".join(critical_missing)))

                # Optional: syslog recovery from suspect -> healthy
                if prev_state == "suspect":
                    log_msg = (
                        "AI_MONITOR: {} (Risk_next_{}s {:.2f}). "
                        "Port recovered from congestion risk.".format(ifname, gate_horizon, risk_score)
                    )
                    log_msg = log_msg.replace('"', "'")[:200]
                    cli.cli('send log 5 "{}"'.format(log_msg))

            LAST_STATE[ifname] = state

        except Exception as e:
            print("Error processing {}: {}".format(ifname, e))

    # ---------- Non-active port summary (down / init / sfpAbsent / etc.) ----------
    if _inactive_ports:
        _sfp_port_risks_all = HEALTH_MGR.get_sfp_port_risks() if HEALTH_MGR is not None else {}
        print("\n  --- Non-Active Ports ({}) ---".format(len(_inactive_ports)))
        for _ia_port, _ia_status in sorted(_inactive_ports, key=lambda x: x[0]):
            # State-based health score
            _ia_status_lower = _ia_status.lower()
            if _ia_status_lower in ("sfpabsent",):
                _ia_health = None  # no SFP, not scorable
                _ia_grade = "-"
                _ia_detail = "No SFP inserted"
            elif _ia_status_lower in ("down", "notconnect"):
                _ia_health = 0.0
                _ia_grade = "F"
                _ia_detail = "Port is administratively or operationally down"
            elif _ia_status_lower in ("errdisabled", "err-disabled", "isolated", "suspended"):
                _ia_health = 5.0
                _ia_grade = "F"
                _ia_detail = "Error state - requires attention"
            elif _ia_status_lower in ("init", "initializing"):
                _ia_health = 30.0
                _ia_grade = "D"
                _ia_detail = "Port is initializing (link not yet up)"
            elif _ia_status_lower.startswith("license"):
                _ia_health = 10.0
                _ia_grade = "F"
                _ia_detail = "License not available for this port"
            else:
                _ia_health = 25.0
                _ia_grade = "D"
                _ia_detail = "Unrecognized non-active state"
            # Check SFP data if available
            _ia_sfp = _sfp_port_risks_all.get(_ia_port, {})
            _ia_sfp_risk = _ia_sfp.get("sfp_risk")
            _ia_rx_margin = _ia_sfp.get("rx_margin")
            _ia_sfp_text = ""
            if _ia_sfp_risk is not None:
                _ia_sfp_health = max(0.0, (1.0 - float(_ia_sfp_risk)) * 100.0)
                _ia_sfp_text = "  SFP:{:.0f}/100".format(_ia_sfp_health)
                if _ia_rx_margin is not None:
                    _ia_sfp_text += " Rx:{:.1f}%".format(float(_ia_rx_margin))
            if _ia_health is not None:
                print("  {:<10s} {:14s}  Health: {:.0f}/100 [{}]  {}{}".format(
                    _ia_port, _ia_status.upper(), _ia_health, _ia_grade, _ia_detail, _ia_sfp_text
                ))
            else:
                print("  {:<10s} {:14s}  Health: N/A     [-]  {}".format(
                    _ia_port, _ia_status.upper(), _ia_detail
                ))
        print("  --- End Non-Active Ports ---")

    # ---------- Composite switch health scoring ----------
    if HEALTH_MGR is not None:
        try:
            # Aggregate per-port fabric risks: take worst-case across all ports
            max_slowdrain_60 = 0.0
            max_oversub_60 = 0.0
            for port_data in ports:
                pname = port_data.get("port", "unknown")
                if pname not in LAST_STATE:
                    continue
                # Reuse inference result cached from the per-port loop (avoids double scoring)
                try:
                    inf = _inference_cache.get(pname)
                    if inf is None:
                        continue
                    sbh = inf.get("scores_by_horizon", {})
                    # 60s horizon for primary risk
                    s60 = sbh.get(60, {})
                    p_sd_60 = float(s60.get("p_slowdrain", 0.0))
                    p_os_60 = float(s60.get("p_oversub", 0.0))
                    max_slowdrain_60 = max(max_slowdrain_60, p_sd_60)
                    max_oversub_60 = max(max_oversub_60, p_os_60)
                except Exception:
                    pass

            fabric_risks = {
                "slow_drain_within_60s": max_slowdrain_60,
                "oversubscription_within_60s": max_oversub_60,
            }
            # Inject mock fabric risks if --mock-fabric= was specified
            if MOCK_FABRIC_SCENARIO and MOCK_FABRIC_SCENARIO in _MOCK_FABRIC_SCENARIOS:
                fabric_risks.update(_MOCK_FABRIC_SCENARIOS[MOCK_FABRIC_SCENARIO])
            # SFP risk is maintained by HEALTH_MGR internally; inject if available
            if HEALTH_MGR._last_sfp and HEALTH_MGR._last_sfp.get("model_available") and \
               HEALTH_MGR._last_sfp.get("n_scored", 0) > 0:
                fabric_risks["sfp_transceiver_health"] = HEALTH_MGR._last_sfp.get("sfp_risk", 0.0)

            composite = HEALTH_MGR.compute_switch_health(port_risks=fabric_risks)
            health_score = composite.get("switch_health", 1.0)
            alert_level = composite.get("alert_level", "healthy")
            available = composite.get("available_components", [])
            missing = composite.get("missing_components", [])

            if HEALTH_SHOW_COMPOSITE:
                contribs = composite.get("component_contributions", {})
                contrib_parts = []
                for comp in sorted(contribs.keys()):
                    c = contribs[comp]
                    comp_health = round(1.0 - float(c.get("risk", 0.0)), 4)
                    contrib_parts.append("{}={:.4f}(w={:.3f})".format(
                        comp, comp_health, c.get("rebalanced_weight", 0.0)
                    ))
                print("\n" + "=" * 70)
                print("  SWITCH HEALTH:  {:.4f}  ({})".format(health_score, alert_level.upper()))
                if contrib_parts:
                    print("  Components: {}".format(", ".join(contrib_parts)))
                if missing:
                    print("  Missing:    {}".format(", ".join(missing)))
                print("  Available:  {}/{}".format(len(available), len(available) + len(missing)))
                # When health is degraded/critical, show per-component breakdown
                if health_score < 0.80 and contribs:
                    # Sort by risk descending to show worst components first
                    _sorted_comps = sorted(contribs.items(),
                        key=lambda kv: kv[1].get("risk", 0), reverse=True)
                    print("  ---")
                    for _cn, _ci in _sorted_comps:
                        _cr = float(_ci.get("risk", 0.0))
                        _ch = round(1.0 - _cr, 4)
                        _cw = _ci.get("rebalanced_weight", 0.0)
                        _cc = _ci.get("contribution", 0.0)
                        if _cr >= 0.30:
                            _tag = "CRITICAL"
                        elif _cr >= 0.10:
                            _tag = "WARNING"
                        else:
                            _tag = "ok"
                        print("    {:<35s} health={:.4f}  risk={:.4f}  w={:.3f}  contrib={:.4f}  [{}]".format(
                            _cn, _ch, _cr, _cw, _cc, _tag))
                print("=" * 70)

            # Syslog on alert level transitions
            if alert_level != HEALTH_LAST_ALERT:
                severity = 6  # informational
                if alert_level in ("critical", "degraded"):
                    severity = 2  # critical/error
                elif alert_level == "warning":
                    severity = 4  # warning
                elif alert_level == "healthy" and HEALTH_LAST_ALERT in ("critical", "degraded"):
                    severity = 5  # notice (recovery)

                log_msg = "AI_HEALTH: switch_health={:.4f} alert={} (was {}) components={}".format(
                    health_score, alert_level, HEALTH_LAST_ALERT, len(available)
                )
                # Add top risk components to syslog
                top_risks = []
                contribs = composite.get("component_contributions", {})
                for comp in sorted(contribs.keys(), key=lambda c: contribs[c].get("risk", 0), reverse=True):
                    risk_val = float(contribs[comp].get("risk", 0.0))
                    if risk_val > 0.05:
                        comp_health = round(1.0 - risk_val, 2)
                        top_risks.append("{}={:.2f}".format(comp, comp_health))
                    if len(top_risks) >= 3:
                        break
                if top_risks:
                    log_msg += " top_component_health=[{}]".format(",".join(top_risks))
                log_msg = log_msg.replace('"', "'")[:250]
                try:
                    cli.cli('send log {} "{}"'.format(severity, log_msg))
                except Exception as e:
                    if DEBUG_CLI:
                        print("HEALTH_SYSLOG: failed: {}".format(e))

                HEALTH_LAST_ALERT = alert_level

        except Exception as e:
            print("HEALTH_COMPOSITE: failed: {}".format(e))

    # Stop local MCP/LLM server after idle timeout when not actively needed.
    _llm_server_idle_maintenance()


if __name__ == "__main__":
    configure_from_argv()
    if LIST_COMPONENTS:
        _print_supported_components()
        sys.exit(0)

    exit_code = 0
    try:
        selected_component = _normalize_component_name(RUN_COMPONENT)
        if selected_component != "monitor":
            exit_code = run_selected_component(selected_component)
        elif RUN_ONCE:
            run_ai_logic()
        else:
            while True:
                run_ai_logic()
                print("\nMonitoring... Press Ctrl+C to stop.")
                time.sleep(POLL_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\nMonitor stopped by user.")
    finally:
        _shutdown_local_services()
    sys.exit(exit_code)
