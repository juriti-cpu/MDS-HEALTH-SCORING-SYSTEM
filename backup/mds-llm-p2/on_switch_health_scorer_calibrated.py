#!/usr/bin/env python3
"""
On-switch health scorer for MDS switches.
Pure Python 3.5+ -- no sklearn, numpy, pandas, or pickle.

Collects protocol health and system resource metrics via cli.cli(),
computes features, z-scores, runs ML models (exported as pure-Python
logistic-regression scorers), and produces a composite switch health score.

Components scored:
  - protocol_health   (218-feature RF, FSPF/RSCN/Zone/FCNS/FLOGI/SMA/FCDomain)
  - system_resources   (24-feature LR + synthetic augmentation, CPU/memory/processes)
  - slow_drain         (ExtraTreesClassifier 60s+300s, per-port -- from on_switch_inference.py)
  - oversubscription   (RandomForestClassifier 60s + ExtraTreesClassifier 300s, per-port -- from on_switch_inference.py)

Designed to be imported by mds_ai_custom.py on NX-OS.
"""

from __future__ import print_function

import math
import os
import re
import sys
import time

# ---------------------------------------------------------------------------
# Try to import NX-OS cli module (not available off-switch)
# ---------------------------------------------------------------------------
try:
    import cli as nxos_cli
    _HAS_CLI = True
except ImportError:
    _HAS_CLI = False

# ---------------------------------------------------------------------------
# Import pure-Python ML scorers
# ---------------------------------------------------------------------------
try:
    import importlib.util
except Exception:
    importlib = None
    try:
        import imp
    except ImportError:
        imp = None


def _load_module(mod_name):
    """Load a module by name, searching exported_models/ and cwd."""
    # Try direct import first
    try:
        m = __import__(mod_name, fromlist=["score"])
        if hasattr(m, "score"):
            return m
    except Exception:
        pass

    # Search in likely paths
    filename = mod_name + ".py"
    candidates = []
    try:
        base = os.path.dirname(os.path.abspath(__file__))
        candidates.append(os.path.join(base, filename))
        candidates.append(os.path.join(base, "exported_models", filename))
    except Exception:
        pass
    try:
        candidates.append(os.path.join(os.getcwd(), filename))
        candidates.append(os.path.join(os.getcwd(), "exported_models", filename))
    except Exception:
        pass

    for path in candidates:
        try:
            if not os.path.isfile(path):
                continue
            if importlib and hasattr(importlib, "util"):
                spec = importlib.util.spec_from_file_location(mod_name, path)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
            elif imp:
                return imp.load_source(mod_name, path)
        except Exception:
            continue
    return None


_protocol_logic = _load_module("protocol_health_logic")
_sysres_logic = _load_module("system_resources_logic")
_sfp_logic = _load_module("sfp_transceiver_health_logic")

# Protocol failure-indicator features with near-zero healthy baseline.
# NORM_PARAMS for these is mean=0, std=1 (each z-score == raw counter value),
# which is CONSISTENT with how the RF was trained (training real data also had
# near-zero values for these counters).  They are NOT masked so the RF can
# detect failures when the counts rise above the training failure thresholds.
#
# Features kept masked (still in _PROTOCOL_ML_PLACEHOLDER_FEATS) are system
# resource gauges (CPU%, memory%, temperatures, SFP power levels, port-status
# bitmasks) whose live-switch values are structurally non-zero (e.g. 42°C
# temperature), causing z-score explosion and spurious ml_risk=1.0.
_PROTOCOL_ML_SAFE_FEATS = frozenset({
    # RSCN storm indicators
    'rscn_rscn_sent_delta', 'rscn_rscn_received_delta',
    'rscn_rscn_acc_sent_delta', 'rscn_rscn_acc_received_delta',
    'rscn_sw_rscn_sent_delta', 'rscn_sw_rscn_received_delta',
    'rscn_sw_rscn_acc_sent_delta', 'rscn_sw_rscn_acc_received_delta',
    'rscn_cswr_sent_delta', 'rscn_cswr_received_delta',
    'rscn_total_sent_rate_5m',
    # FSPF errors and instability (near-zero on healthy switch)
    'fspf_spf_computations_delta', 'fspf_tx_retransmitted_lsu_delta',
    'fspf_rx_error_packets_delta', 'fspf_checksum_errors_delta',
    'fspf_retransmit_count_delta', 'fspf_dead_interval_expiry_delta',
    'fspf_nbr_state_transitions_delta', 'fspf_lsdb_change_count_delta',
    'fspf_spf_rate_5m', 'fspf_error_rate_5m', 'fspf_spf_sustained_3poll',
    'fspf_dead_interval_rate_5m', 'fspf_lsdb_change_rate_5m',
    'fspf_adjacency_instability_5m',
    # FCdomain instability
    'fcdomain_instability_5m', 'fcdomain_disruptive_reconfigs_delta',
    'fcdomain_non_disruptive_reconfigs_delta',
    'fcdomain_principal_switch_selections_delta',
    'fcdomain_local_was_principal_delta',
    # Zone merge/reject failures
    'zone_merge_rejects_sent_delta', 'zone_merge_rejects_recvd_delta',
    'zone_change_rejects_recvd_delta', 'zone_rscn_sent_delta',
    'zone_merge_requests_recvd_delta', 'zone_merge_requests_sent_delta',
    'zone_reject_rate_5m', 'zone_merge_activity_5m',
    # FCNS name-server rejections
    'fcns_reject_responses_sent_delta', 'fcns_reject_rate_5m',
    'fcns_deregistration_requests_received_delta', 'fcns_dereg_rate_5m',
    # FC2 packet drops (should be near-zero on healthy switch)
    'fc2_total_txdrop_delta', 'fc2_total_rxdrop_delta',
    'fc2_total_txerr_delta', 'fc2_very_bad_frames_rx_delta',
    'fc2_drop_total_txdrop_delta', 'fc2_drop_total_rxdrop_delta',
    'fc2_drop_total_txerr_delta', 'fc2_drop_rate_5m',
    # Interface error counters (near-zero on healthy switch)
    'intf_ctr_crc_fcs_delta', 'intf_ctr_link_failures_delta',
    'intf_ctr_sync_losses_delta', 'intf_ctr_signal_losses_delta',
    'intf_ctr_input_errors_delta', 'intf_ctr_output_errors_delta',
    'intf_ctr_output_discards_delta', 'intf_ctr_fib_drops_delta',
    'intf_ctr_timeout_discards_delta', 'intf_ctr_credit_loss_delta',
    'intf_ctr_input_ols_delta', 'intf_ctr_zone_drops_delta',
    'intf_ctr_output_ols_delta', 'intf_error_rate_5m', 'link_flap_rate_5m',
    # Flogi / login instability
    'flogi_change_3poll', 'flogi_churn_rate_5m',
    # FCNS query-delta counters (rejects only — normal queries remain masked)
    'fcns_rscns_received_delta', 'fcns_rscns_sent_delta',
})

# Build set of placeholder features that DO need masking: any feature whose
# NORM_PARAMS is the default (mean=0, std=1) AND which is NOT a near-zero
# protocol failure indicator.  Masking prevents z-score explosion when the
# live switch reports non-trivially-nonzero values for gauges that were
# zero in the training data (e.g. temperatures, CPU %, SFP dBm levels).
_PROTOCOL_ML_PLACEHOLDER_FEATS = set()
if _protocol_logic is not None and hasattr(_protocol_logic, 'NORM_PARAMS'):
    for _pf, _pv in _protocol_logic.NORM_PARAMS.items():
        _pmn = _pv['mean'] if isinstance(_pv, dict) else _pv[0]
        _psd = _pv['std']  if isinstance(_pv, dict) else _pv[1]
        if _pmn == 0.0 and _psd == 1.0 and _pf not in _PROTOCOL_ML_SAFE_FEATS:
            _PROTOCOL_ML_PLACEHOLDER_FEATS.add(_pf)


# ========================== COMPONENT WEIGHTS ==========================
# Median-normalized across all 10 Bayesian shrinkage v4 runs
# (5 imputation methods x 2 prior modes; per-component median then normalize)
# Method: bayesian_shrinkage_v4_bug_count_per_comp_alpha
# Updated: 2026-04-09 by calibration_study/median_normalize_weights.py
# See calibration_study/calibration_study_results.json for full derivation.
COMPONENT_WEIGHTS = {
    "slow_drain_within_60s":       0.2358,
    "sfp_transceiver_health":      0.1904,
    "oversubscription_within_60s": 0.1417,
    "protocol_health":             0.2673,
    "system_resources":            0.1648,
}

ALERT_THRESHOLDS = {
    "healthy":  0.80,
    "warning":  0.60,
    "degraded": 0.40,
    "critical": 0.0,
}


# ========================== CLI PARSERS ==========================
# Minimal parsers for on-switch use -- extract only what the ML models need.
# These mirror the off-switch parsers in mds_protocol_parsers.py but are
# self-contained, pure-Python, and 3.5-compatible.

def _safe_float(s, default=0.0):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def _safe_int(s, default=0):
    try:
        return int(s)
    except (TypeError, ValueError):
        return default


def _cli(cmd):
    """Run a NX-OS CLI command and return output string."""
    if not _HAS_CLI:
        return ""
    try:
        return str(nxos_cli.cli(cmd))
    except Exception:
        return ""


def parse_show_vsan(output):
    """Extract list of active VSAN IDs (skip 4094)."""
    vsans = []
    for m in re.finditer(r'vsan\s+(\d+)\s', output, re.IGNORECASE):
        vid = _safe_int(m.group(1))
        if vid > 0 and vid != 4094:
            vsans.append(vid)
    return sorted(set(vsans))


def parse_flogi_database(output):
    """Parse 'show flogi database' -> {vsan: {flogi_total, flogi_distinct_port_names, flogi_distinct_node_names, flogi_interfaces_with_logins, flogi_max_per_interface}}"""
    result = {}
    current_vsan = None
    port_names = set()
    node_names = set()
    intf_counts = {}  # interface -> login count
    count = 0

    for line in output.splitlines():
        vm = re.match(r'.*[Vv][Ss][Aa][Nn]\s*:?\s*(\d+)', line)
        if vm:
            if current_vsan is not None:
                result[current_vsan] = {
                    "flogi_total": count,
                    "flogi_distinct_port_names": len(port_names),
                    "flogi_distinct_node_names": len(node_names),
                    "flogi_interfaces_with_logins": len(intf_counts),
                    "flogi_max_per_interface": max(intf_counts.values()) if intf_counts else 0,
                }
            current_vsan = _safe_int(vm.group(1))
            port_names = set()
            node_names = set()
            intf_counts = {}
            count = 0
            continue

        # FLOGI entry line:  fc1/1  0xef0000  0x20:00:... 0x10:00:...
        cols = line.split()
        if len(cols) >= 4 and re.match(r'(fc|port-channel)', cols[0], re.IGNORECASE):
            count += 1
            intf = cols[0].lower()
            intf_counts[intf] = intf_counts.get(intf, 0) + 1
            if len(cols) >= 3:
                port_names.add(cols[2])
            if len(cols) >= 4:
                node_names.add(cols[3])

    if current_vsan is not None:
        result[current_vsan] = {
            "flogi_total": count,
            "flogi_distinct_port_names": len(port_names),
            "flogi_distinct_node_names": len(node_names),
            "flogi_interfaces_with_logins": len(intf_counts),
            "flogi_max_per_interface": max(intf_counts.values()) if intf_counts else 0,
        }
    return result


def parse_fcns_database(output):
    """Parse 'show fcns database' -> {vsan: {fcns_total_entries}}"""
    result = {}
    current_vsan = None
    count = 0
    for line in output.splitlines():
        vm = re.match(r'.*[Vv][Ss][Aa][Nn]\s*:?\s*(\d+)', line)
        if vm:
            if current_vsan is not None:
                result[current_vsan] = {"fcns_total_entries": count}
            current_vsan = _safe_int(vm.group(1))
            count = 0
            continue
        # Count data lines (contain FCID pattern like 0xNNNNNN)
        if current_vsan is not None and re.search(r'0x[0-9a-fA-F]{6}', line):
            count += 1
    if current_vsan is not None:
        result[current_vsan] = {"fcns_total_entries": count}
    return result


def parse_fcns_statistics(output):
    """Parse 'show fcns statistics' -> {vsan: {fcns_*}}"""
    result = {}
    current_vsan = None
    for line in output.splitlines():
        vm = re.match(r'.*[Vv][Ss][Aa][Nn]\s*:?\s*(\d+)', line)
        if vm:
            current_vsan = _safe_int(vm.group(1))
            result.setdefault(current_vsan, {})
            continue
        if current_vsan is None:
            continue
        low = line.lower().strip()
        m = re.match(r'(.+?)\s*[:=]\s*(\d+)', low)
        if m:
            key_raw = m.group(1).strip()
            val = _safe_int(m.group(2))
            if "registration" in key_raw and "request" in key_raw and "received" in key_raw:
                result[current_vsan]["fcns_registration_requests_received"] = val
            elif "deregistration" in key_raw and "request" in key_raw and "received" in key_raw:
                result[current_vsan]["fcns_deregistration_requests_received"] = val
            elif "reject" in key_raw and "response" in key_raw and "sent" in key_raw:
                result[current_vsan]["fcns_reject_responses_sent"] = val
            elif "rscn" in key_raw and "received" in key_raw:
                result[current_vsan]["fcns_rscns_received"] = val
            elif "rscn" in key_raw and "sent" in key_raw:
                result[current_vsan]["fcns_rscns_sent"] = val
            elif "query" in key_raw and "received" in key_raw:
                result[current_vsan]["fcns_queries_received"] = val
            elif "query" in key_raw and "sent" in key_raw:
                result[current_vsan]["fcns_queries_sent"] = val
    return result


def parse_rscn_scr_table(output, vsan_id):
    """Parse 'show rscn scr-table vsan N' -> {vsan: {rscn_scr_entries}}"""
    count = 0
    for line in output.splitlines():
        if re.search(r'0x[0-9a-fA-F]', line) and not line.strip().startswith('#'):
            count += 1
    return {vsan_id: {"rscn_scr_entries": count}}


def parse_rscn_statistics(output, vsan_id):
    """Parse 'show rscn statistics vsan N' -> {vsan: {rscn_*}}"""
    d = {}
    key_map = {
        "scr received": "rscn_scr_received",
        "scr acc sent": "rscn_scr_acc_sent",
        "scr rjt sent": "rscn_scr_rjt_sent",
        "rscn received": "rscn_rscn_received",
        "rscn sent": "rscn_rscn_sent",
        "rscn acc received": "rscn_rscn_acc_received",
        "rscn acc sent": "rscn_rscn_acc_sent",
        "rscn rjt received": "rscn_rscn_rjt_received",
        "rscn rjt sent": "rscn_rscn_rjt_sent",
        "sw-rscn received": "rscn_sw_rscn_received",
        "sw-rscn sent": "rscn_sw_rscn_sent",
        "sw-rscn acc received": "rscn_sw_rscn_acc_received",
        "sw-rscn acc sent": "rscn_sw_rscn_acc_sent",
        "sw-rscn rjt received": "rscn_sw_rscn_rjt_received",
        "sw-rscn rjt sent": "rscn_sw_rscn_rjt_sent",
        "cswr received": "rscn_cswr_received",
        "cswr sent": "rscn_cswr_sent",
        "cswr acc received": "rscn_cswr_acc_received",
        "cswr acc sent": "rscn_cswr_acc_sent",
        "cswr rjt received": "rscn_cswr_rjt_received",
        "cswr rjt sent": "rscn_cswr_rjt_sent",
        "cswr rjt not sent": "rscn_cswr_rjt_not_sent",
    }
    for line in output.splitlines():
        low = line.lower().strip()
        for pattern, key in key_map.items():
            if pattern in low:
                m = re.search(r'(\d+)\s*$', low)
                if m:
                    d[key] = _safe_int(m.group(1))
    return {vsan_id: d}


def parse_fspf(output, vsan_id):
    """Parse 'show fspf vsan N' -> {vsan: {fspf_*}}"""
    d = {}
    key_map = {
        "spf computation": "fspf_spf_computations",
        "checksum error": "fspf_checksum_errors",
        "lsr count": "fspf_lsr_count",
        "max age": "fspf_lsr_maxage",
    }
    for line in output.splitlines():
        low = line.lower().strip()
        # Operational state
        if "admin" not in low and "operational" in low and "state" in low:
            d["fspf_operational_up"] = 1 if "up" in low else 0
        for pattern, key in key_map.items():
            if pattern in low:
                m = re.search(r'(\d+)\s*$', low)
                if m:
                    d[key] = _safe_int(m.group(1))
    return {vsan_id: d}


def parse_fspf_statistics(output, vsan_id):
    """Parse 'show fspf statistics vsan N' -> {vsan: {fspf_*}}"""
    d = {}
    key_map = {
        "transmitted hello": "fspf_tx_hello",
        "received hello": "fspf_rx_hello",
        "transmitted lsu": "fspf_tx_lsu",
        "received lsu": "fspf_rx_lsu",
        "transmitted lsa": "fspf_tx_lsa",
        "received lsa": "fspf_rx_lsa",
        "error packet": "fspf_rx_error_packets",
        "retransmitted lsu": "fspf_tx_retransmitted_lsu",
        "neighbor state": "fspf_nbr_state_transitions",
        "dead interval": "fspf_dead_interval_expiry",
        "lsdb change": "fspf_lsdb_change_count",
        "retransmit count": "fspf_retransmit_count",
    }
    for line in output.splitlines():
        low = line.lower().strip()
        for pattern, key in key_map.items():
            if pattern in low:
                m = re.search(r'(\d+)', low)
                if m:
                    d[key] = _safe_int(m.group(1))
    return {vsan_id: d}


def parse_fcdomain_address_allocation(output, vsan_id):
    """Parse 'show fcdomain address-allocation vsan N'"""
    d = {}
    for line in output.splitlines():
        low = line.lower().strip()
        if "free" in low:
            m = re.search(r'(\d+)', low)
            if m:
                d["fcdomain_free_fcids"] = _safe_int(m.group(1))
        elif "assigned" in low:
            m = re.search(r'(\d+)', low)
            if m:
                d["fcdomain_assigned_fcids"] = _safe_int(m.group(1))
        elif "reserved" in low:
            m = re.search(r'(\d+)', low)
            if m:
                d["fcdomain_reserved_fcids"] = _safe_int(m.group(1))
    return {vsan_id: d}


def parse_fcdomain_statistics(output):
    """Parse 'show fcdomain statistics' -> {vsan: {fcdomain_*}}"""
    result = {}
    current_vsan = None
    for line in output.splitlines():
        vm = re.match(r'.*[Vv][Ss][Aa][Nn]\s*:?\s*(\d+)', line)
        if vm:
            current_vsan = _safe_int(vm.group(1))
            result.setdefault(current_vsan, {})
            continue
        if current_vsan is None:
            continue
        low = line.lower().strip()
        if "principal switch selection" in low:
            m = re.search(r'(\d+)', low)
            if m:
                result[current_vsan]["fcdomain_principal_switch_selections"] = _safe_int(m.group(1))
        elif "non-disruptive" in low and "reconfig" in low:
            m = re.search(r'(\d+)', low)
            if m:
                result[current_vsan]["fcdomain_non_disruptive_reconfigs"] = _safe_int(m.group(1))
        elif "disruptive" in low and "reconfig" in low:
            m = re.search(r'(\d+)', low)
            if m:
                result[current_vsan]["fcdomain_disruptive_reconfigs"] = _safe_int(m.group(1))
        elif "local switch was principal" in low:
            m = re.search(r'(\d+)', low)
            if m:
                result[current_vsan]["fcdomain_local_was_principal"] = _safe_int(m.group(1))
    return result


def parse_fcdomain_vsan(output, vsan_id):
    """Parse 'show fcdomain vsan N' -> {vsan: {fcdomain_state_stable, fcdomain_is_principal}}"""
    d = {}
    for line in output.splitlines():
        low = line.lower().strip()
        if "state" in low:
            d["fcdomain_state_stable"] = 1 if "stable" in low else 0
        if "principal" in low and "local" in low:
            d["fcdomain_is_principal"] = 1
    return {vsan_id: d}


def parse_fcdomain_status(output):
    """Parse 'show fcdomain status' -> {fcdomain_distribution_enabled}"""
    enabled = 1 if re.search(r'fcdomain distribution is enabled', output, re.I) else 0
    return {"fcdomain_distribution_enabled": enabled}


def parse_zone_statistics(output, vsan_id):
    """Parse 'show zone statistics vsan N' -> {vsan: {zone_*}}"""
    d = {}
    key_map = {
        "merge request": ("zone_merge_requests_sent", "zone_merge_requests_recvd"),
        "merge accept": ("zone_merge_accepts_sent", "zone_merge_accepts_recvd"),
        "merge reject": ("zone_merge_rejects_sent", "zone_merge_rejects_recvd"),
        "change request": ("zone_change_requests_sent", "zone_change_requests_recvd"),
        "change reject": ("zone_change_rejects_sent", "zone_change_rejects_recvd"),
    }
    # Also capture zone RSCN sent (single counter line)
    rscn_m = re.search(r'Number of RSCN Sent:\s*(\d+)', output, re.I)
    if rscn_m:
        d["zone_rscn_sent"] = _safe_int(rscn_m.group(1))
    for line in output.splitlines():
        low = line.lower().strip()
        for pattern, (sent_key, recvd_key) in key_map.items():
            if pattern in low:
                nums = re.findall(r'(\d+)', low)
                if len(nums) >= 2:
                    d[sent_key] = _safe_int(nums[-2])
                    d[recvd_key] = _safe_int(nums[-1])
                elif len(nums) == 1:
                    if "sent" in low:
                        d[sent_key] = _safe_int(nums[0])
                    elif "recvd" in low or "received" in low:
                        d[recvd_key] = _safe_int(nums[0])
    return {vsan_id: d}


def parse_zone_status(output):
    """Parse 'show zone status' -> {vsan: {zone_*}}"""
    result = {}
    current_vsan = None
    for line in output.splitlines():
        vm = re.match(r'.*[Vv][Ss][Aa][Nn]\s*:?\s*(\d+)', line)
        if vm:
            current_vsan = _safe_int(vm.group(1))
            result.setdefault(current_vsan, {})
            continue
        if current_vsan is None:
            continue
        low = line.lower().strip()
        if "default zone" in low:
            result[current_vsan]["zone_default_permit"] = 1 if "permit" in low else 0
        elif "distribution" in low and "full" in low:
            result[current_vsan]["zone_distribute_full"] = 1 if "full" in low else 0
        elif "mode" in low and "enhanced" in low:
            result[current_vsan]["zone_mode_enhanced"] = 1 if "enhanced" in low else 0
        elif "full database" in low or "full zoneset" in low:
            m = re.search(r'(\d+)\s*byte', low)
            if m:
                result[current_vsan]["zone_full_db_bytes"] = _safe_int(m.group(1))
            m = re.search(r'(\d+)\s*zone(?:set)?[^s]', low)
            if m:
                if "zoneset" in low:
                    result[current_vsan]["zone_full_db_zonesets"] = _safe_int(m.group(1))
                else:
                    result[current_vsan]["zone_full_db_zones"] = _safe_int(m.group(1))
        elif "active" in low and ("database" in low or "zoneset" in low):
            result[current_vsan]["zone_active_db_available"] = 1
            m = re.search(r'(\d+)\s*byte', low)
            if m:
                result[current_vsan]["zone_active_db_bytes"] = _safe_int(m.group(1))
            m = re.search(r'(\d+)\s*zone[^s]', low)
            if m:
                result[current_vsan]["zone_active_db_zones"] = _safe_int(m.group(1))
    return result


def parse_zone_member_count(output, vsan_id):
    """Parse 'show zoneset active vsan N' -> {vsan: {zone_member_count, zone_active_zone_count}}"""
    member_count = 0
    zone_count = 0
    for line in output.splitlines():
        if re.match(r"\s+zone\s+name\s+", line, re.I):
            zone_count += 1
        if re.match(r"\s+(pwwn|device-alias|fcid|interface)\s+", line, re.I):
            member_count += 1
    return {
        vsan_id: {
            "zone_member_count": member_count,
            "zone_active_zone_count": zone_count,
        }
    }


def parse_interface_brief(output):
    """Parse 'show interface brief' -> dict of intf_brief_* features."""
    d = {
        "intf_brief_total_ports": 0,
        "intf_brief_up_ports": 0,
        "intf_brief_used_port_count": 0,
        "intf_brief_error_state_count": 0,
        "intf_brief_mode_F": 0,
        "intf_brief_mode_TE": 0,
        "intf_brief_status_up": 0,
        "intf_brief_status_trunking": 0,
        "intf_brief_status_down": 0,
        "intf_brief_status_sfpAbsent": 0,
        "intf_brief_status_init": 0,
        "intf_brief_status_other": 0,
    }
    # Also track FLOGI login interfaces
    flogi_per_intf = {}

    for line in output.splitlines():
        # fc1/1  1  --  F  ...  up  ...
        if not re.match(r'\s*(fc|port-channel)', line, re.I):
            continue
        cols = line.split()
        if len(cols) < 4:
            continue
        d["intf_brief_total_ports"] += 1

        status = cols[-1].lower() if cols else ""
        mode = ""
        for c in cols:
            cu = c.upper()
            if cu in ("F", "FL", "E", "TE", "TF", "SD", "ST", "NP", "auto", "--"):
                mode = cu
                break

        if mode == "F" or mode == "FL":
            d["intf_brief_mode_F"] += 1
        elif mode == "TE" or mode == "TF":
            d["intf_brief_mode_TE"] += 1

        if "up" == status:
            d["intf_brief_status_up"] += 1
            d["intf_brief_up_ports"] += 1
        elif "trunking" == status:
            d["intf_brief_status_trunking"] += 1
            d["intf_brief_up_ports"] += 1
        elif "down" == status:
            d["intf_brief_status_down"] += 1
        elif "sfpabsent" in status or "nosfp" in status:
            d["intf_brief_status_sfpAbsent"] += 1
        elif "init" in status or "initializ" in status:
            d["intf_brief_status_init"] += 1
        else:
            d["intf_brief_status_other"] += 1

        # Error states: errDisabled, linkFailure, etc.
        if "err" in status or "fail" in status:
            d["intf_brief_error_state_count"] += 1

        if "up" == status or "trunking" == status:
            d["intf_brief_used_port_count"] += 1

    total = d["intf_brief_total_ports"]
    d["intf_brief_port_utilization_pct"] = (
        100.0 * d["intf_brief_used_port_count"] / total if total > 0 else 0.0
    )
    return d


def parse_fspf_interface(output, vsan_id):
    """Parse 'show fspf interface vsan N' -> {vsan: {fspf_intf_*}}"""
    d = {
        "fspf_intf_count": 0,
        "fspf_intf_full_count": 0,
        "fspf_intf_cost_min": 0,
        "fspf_intf_cost_max": 0,
        "fspf_intf_distinct_neighbor_count": 0,
        "fspf_intf_rx_hello_total": 0,
        "fspf_intf_tx_hello_total": 0,
    }
    costs = []
    neighbors = set()

    for line in output.splitlines():
        low = line.lower().strip()
        # Interface section header: "FSPF interface fc1/1 ..."
        if re.match(r'fspf\s+interface\s+(fc|port-channel)', low):
            d["fspf_intf_count"] += 1

        if "neighbor" in low and "domain" in low:
            m = re.search(r'(\d+)', low)
            if m:
                neighbors.add(m.group(1))

        if "fspf state" in low and "full" in low:
            d["fspf_intf_full_count"] += 1

        if "cost" in low:
            m = re.search(r'cost\s*[=:]\s*(\d+)', low)
            if m:
                costs.append(_safe_int(m.group(1)))

        # Hello counters
        if "hello" in low and "in" in low:
            m = re.search(r'(\d+)', low)
            if m:
                d["fspf_intf_rx_hello_total"] += _safe_int(m.group(1))
        if "hello" in low and "out" in low:
            m = re.search(r'(\d+)', low)
            if m:
                d["fspf_intf_tx_hello_total"] += _safe_int(m.group(1))

    if costs:
        d["fspf_intf_cost_min"] = min(costs)
        d["fspf_intf_cost_max"] = max(costs)
    d["fspf_intf_distinct_neighbor_count"] = len(neighbors)

    return {vsan_id: d}


def parse_fspf_database(output, vsan_id):
    """Parse 'show fspf database vsan N' -> {vsan: {fspf_db_*}}"""
    domains = set()
    links = 0
    neighbors = set()
    local_domain = 0

    for line in output.splitlines():
        low = line.lower().strip()
        # "Local Domain ID: 0x12(18)"
        if "local domain" in low or "local switch" in low:
            m = re.search(r'(\d+)\s*\)', low)
            if not m:
                m = re.search(r'0x([0-9a-fA-F]+)', low)
                if m:
                    local_domain = int(m.group(1), 16)
            else:
                local_domain = _safe_int(m.group(1))

        # "LSRID: 0xNN (domain NN)"
        if re.search(r'lsr\s*id|domain\s+id', low):
            m = re.search(r'domain\s+(\d+)', low)
            if m:
                domains.add(_safe_int(m.group(1)))
            else:
                m2 = re.search(r'0x([0-9a-fA-F]+)', low)
                if m2:
                    domains.add(int(m2.group(1), 16))

        # Link lines: "Interface fc1/1, Neighbor domain: 0xNN"
        if "neighbor" in low and ("interface" in low or "link" in low):
            links += 1
            mn = re.search(r'neighbor.*?domain.*?(\d+)', low)
            if mn:
                neighbors.add(_safe_int(mn.group(1)))
            else:
                mn2 = re.search(r'neighbor.*?0x([0-9a-fA-F]+)', low)
                if mn2:
                    neighbors.add(int(mn2.group(1), 16))

    domain_count = len(domains)
    path_diversity = float(links) / float(domain_count) if domain_count > 0 else 0.0

    return {vsan_id: {
        "fspf_db_domain_count": domain_count,
        "fspf_db_total_links": links,
        "fspf_db_path_diversity": path_diversity,
        "fspf_db_distinct_neighbors": len(neighbors),
        "fspf_local_domain_id": local_domain,
    }}


# ─── Environment parsers ────────────────────────────────────────────────────

def parse_environment_temperature(output):
    """Parse 'show environment temperature' -> {env_sensor_count, env_sensor_ok_count, ...}"""
    d = {
        "env_sensor_count": 0, "env_sensor_ok_count": 0,
        "env_inlet_temp_max": 0, "env_outlet_temp_max": 0,
        "env_asic_temp_max": 0, "env_cpu_temp": 0,
        "env_temp_minor_margin_min": 0,
    }
    sensors = []
    for line in output.splitlines():
        m = re.match(
            r'^\s*(\d+)\s+(\S+)\s+(?:\(\w+\))?\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)', line)
        if m:
            sensors.append({
                "name": m.group(2).lower(),
                "major": _safe_int(m.group(3)),
                "minor": _safe_int(m.group(4)),
                "cur": _safe_int(m.group(5)),
                "status": m.group(6).lower(),
            })
    d["env_sensor_count"] = len(sensors)
    d["env_sensor_ok_count"] = sum(1 for s in sensors if s["status"] == "ok")
    inlets = [s for s in sensors if "intake" in s["name"] or "inlet" in s["name"]]
    outlets = [s for s in sensors if "outlet" in s["name"]]
    asics = [s for s in sensors if s["name"] in ("axe35", "ioslice0", "ioslice1", "asic", "memory")]
    cpus = [s for s in sensors if "cpu" in s["name"]]
    d["env_inlet_temp_max"] = max((s["cur"] for s in inlets), default=0) if inlets else 0
    d["env_outlet_temp_max"] = max((s["cur"] for s in outlets), default=0) if outlets else 0
    d["env_asic_temp_max"] = max((s["cur"] for s in asics), default=0) if asics else 0
    d["env_cpu_temp"] = max((s["cur"] for s in cpus), default=0) if cpus else 0
    margins = [s["minor"] - s["cur"] for s in sensors if s["minor"] > 0]
    d["env_temp_minor_margin_min"] = min(margins) if margins else 0
    return d


def parse_environment_fan(output):
    """Parse 'show environment fan' -> {env_fan_total, env_fan_ok, ...}"""
    fans = []
    for line in output.splitlines():
        m = re.match(r'^\s*(ChassisFan\d+|Fan_in_PS\d+)\s+(.+)', line, re.I)
        if m:
            sm = re.search(r'\b(Ok|Absent|Failure|Shutdown)\b', m.group(2), re.I)
            fans.append(sm.group(1).lower() if sm else "unknown")
    total = len(fans)
    ok = sum(1 for f in fans if f == "ok")
    absent = sum(1 for f in fans if f == "absent")
    return {
        "env_fan_total": total, "env_fan_ok": ok,
        "env_fan_absent": absent,
        "env_fan_all_ok": 1 if total > 0 and ok == total - absent else 0,
    }


def parse_environment_power(output):
    """Parse 'show environment power' -> {env_psu_total, env_psu_ok, ...}"""
    psu_total = psu_ok = psu_absent = 0
    for line in output.splitlines():
        pm = re.match(r'^\s*(\d+)\s+\S+\s+[\d.]+\s+[\d.]+\s+(\S+)', line)
        if pm:
            status = pm.group(2).lower()
            psu_total += 1
            if status == "ok":
                psu_ok += 1
            elif status == "absent":
                psu_absent += 1
    cap_m = re.search(r'Total Power Capacity\s+([\d.]+)\s*W', output, re.I)
    alloc_m = re.search(r'Total Power Allocated.*?([\d.]+)\s*W', output, re.I)
    avail_m = re.search(r'Total Power Available\s+([\d.]+)\s*W', output, re.I)
    redun_m = re.search(r'redundancy operational mode\s*:\s*(\S+)', output, re.I)
    return {
        "env_psu_total": psu_total, "env_psu_ok": psu_ok, "env_psu_absent": psu_absent,
        "env_power_capacity_w": float(cap_m.group(1)) if cap_m else 0.0,
        "env_power_allocated_w": float(alloc_m.group(1)) if alloc_m else 0.0,
        "env_power_available_w": float(avail_m.group(1)) if avail_m else 0.0,
        "env_power_redundancy_ok": 1 if redun_m and redun_m.group(1).lower() == "redundant" else 0,
    }


# ─── Module parser ───────────────────────────────────────────────────────────

def parse_module(output):
    """Parse 'show module' -> {module_total, module_active, ...}"""
    statuses = []
    for line in output.splitlines():
        mm = re.match(
            r'^\s*(\d+)\s+(\d+)\s+.+?\s+(active|ok|ha-standby|powered-dn|'
            r'powered-up|failure|initializing|testing)\s*\*?',
            line, re.I)
        if mm:
            statuses.append(mm.group(3).lower())
    diag_pass = diag_fail = 0
    in_diag = False
    for line in output.splitlines():
        if re.search(r'Online Diag Status', line, re.I):
            in_diag = True
            continue
        if in_diag:
            dm = re.match(r'^\s*(\d+)\s+(Pass|Fail)', line, re.I)
            if dm:
                if dm.group(2).lower() == "pass":
                    diag_pass += 1
                else:
                    diag_fail += 1
    return {
        "module_total": len(statuses),
        "module_active": sum(1 for s in statuses if s in ("active", "ok", "powered-up")),
        "module_standby": sum(1 for s in statuses if s == "ha-standby"),
        "module_powered_dn": sum(1 for s in statuses if s == "powered-dn"),
        "module_failed": sum(1 for s in statuses if s == "failure"),
        "module_diag_pass": diag_pass,
        "module_diag_fail": diag_fail,
    }


# ─── CPU history parser ─────────────────────────────────────────────────────

def parse_processes_cpu_history(output):
    """Parse 'show processes cpu history' -> {cpu_history_*}"""
    d = {"cpu_history_1m_avg_pct": 0.0, "cpu_history_5m_avg_pct": 0.0,
         "cpu_history_15m_avg_pct": 0.0, "cpu_history_peak_60s_pct": 0.0}
    for line in output.splitlines():
        m1 = re.search(r'1\s*[mM]in[^,\d]*(\d+\.?\d*)\s*%?', line)
        m5 = re.search(r'5\s*[mM]in[^,\d]*(\d+\.?\d*)\s*%?', line)
        m15 = re.search(r'15\s*[mM]in[^,\d]*(\d+\.?\d*)\s*%?', line)
        if m1:
            d["cpu_history_1m_avg_pct"] = float(m1.group(1))
        if m5:
            d["cpu_history_5m_avg_pct"] = float(m5.group(1))
        if m15:
            d["cpu_history_15m_avg_pct"] = float(m15.group(1))
    in_60s = False
    max_hash = 0
    for line in output.splitlines():
        if re.search(r'per second.*last 60', line, re.I):
            in_60s = True
            continue
        if in_60s:
            if re.search(r'per minute', line, re.I):
                in_60s = False
                continue
            hcount = line.count("#")
            if hcount > max_hash:
                max_hash = hcount
    if max_hash > 0 and d["cpu_history_peak_60s_pct"] == 0.0:
        d["cpu_history_peak_60s_pct"] = min(100.0, round(max_hash / 0.72, 1))
    return d


# ─── FC2 parsers ─────────────────────────────────────────────────────────────

def parse_fc2_port_brief(output):
    """Parse 'show fc2 port brief' -> {fc2_port_total, fc2_port_up, ...}"""
    port_up = port_down = port_total = 0
    total_tx = total_rx = total_txdrop = total_rxdrop = total_txerr = 0
    very_bad = 0
    section = None
    for line in output.splitlines():
        bm = re.match(r'^\s+(\d+)\s+fc2_very_bad_frames_rx', line)
        if bm:
            very_bad = _safe_int(bm.group(1))
            continue
        if re.match(r'^(FC|LB|VFC)\b', line.strip()):
            section = line.strip().split()[0]
            continue
        if section == "FC":
            dm = re.match(
                r'^\s+([0-9a-f]+)\s+([UD])\s+(\d+)\s+(\d+)'
                r'\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',
                line, re.I)
            if dm:
                port_total += 1
                if dm.group(2).upper() == "U":
                    port_up += 1
                else:
                    port_down += 1
                total_tx += _safe_int(dm.group(5))
                total_txdrop += _safe_int(dm.group(6))
                total_txerr += _safe_int(dm.group(7))
                total_rx += _safe_int(dm.group(8))
                total_rxdrop += _safe_int(dm.group(9))
    return {
        "fc2_port_total": port_total, "fc2_port_up": port_up,
        "fc2_port_down": port_down,
        "fc2_total_txpkts": total_tx, "fc2_total_rxpkts": total_rx,
        "fc2_total_txdrop": total_txdrop, "fc2_total_rxdrop": total_rxdrop,
        "fc2_total_txerr": total_txerr, "fc2_very_bad_frames_rx": very_bad,
    }


def parse_fc2_port_drops(output):
    """Parse 'show fc2 port drops' -> {fc2_drop_*}"""
    drop_ports = total_txdrop = total_rxdrop = total_txerr = 0
    for line in output.splitlines():
        dm = re.match(
            r'^\s+([0-9a-f]+)\s+([UD])\s+(\d+)\s+(\d+)'
            r'\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',
            line, re.I)
        if dm:
            td = _safe_int(dm.group(6))
            te = _safe_int(dm.group(7))
            rd = _safe_int(dm.group(9))
            if td > 0 or te > 0 or rd > 0:
                drop_ports += 1
            total_txdrop += td
            total_txerr += te
            total_rxdrop += rd
    return {
        "fc2_drop_port_count": drop_ports,
        "fc2_drop_total_txdrop": total_txdrop,
        "fc2_drop_total_rxdrop": total_rxdrop,
        "fc2_drop_total_txerr": total_txerr,
    }


def parse_fc2_flogi(output):
    """Parse 'show fc2 flogi' -> {fc2_flogi_entry_count, fc2_flogi_distinct_vsans}"""
    entries = 0
    vsans_seen = set()
    for line in output.splitlines():
        m = re.match(
            r'^\s+([0-9a-f]+)\s+(\d+)\s+([0-9a-f]+)\s+(\d+)\s+([0-9a-f]+)\s+(\d+)',
            line, re.I)
        if m:
            entries += 1
            vsans_seen.add(int(m.group(2)))
    return {"fc2_flogi_entry_count": entries, "fc2_flogi_distinct_vsans": len(vsans_seen)}


def parse_fc2_vsan(output):
    """Parse 'show fc2 vsan' -> {fc2_vsan_total, fc2_vsan_active}"""
    total = active = 0
    for line in output.splitlines():
        m = re.match(r'^\s+(\d+)\s+([0-9a-f]+)\s+(\d+)\s+(\d+)\s+\S+\s+(\d+)', line, re.I)
        if m:
            total += 1
            if int(m.group(2), 16) > 1:
                active += 1
    return {"fc2_vsan_total": total, "fc2_vsan_active": active}


# ─── Logging parser ──────────────────────────────────────────────────────────

def parse_logging_last(output):
    """Parse 'show logging last 500' -> {log_total_lines, log_severity_*, ...}"""
    d = {"log_total_lines": 0}
    for i in range(8):
        d["log_severity_%d" % i] = 0
    d.update({"log_fc2_events": 0, "log_zone_events": 0, "log_link_events": 0,
              "log_fspf_events": 0, "log_vsan_events": 0, "log_config_events": 0,
              "log_distinct_facilities": 0})
    syslog_re = re.compile(r'^\d{4}\s+\w+\s+\d+\s+[\d:]+\s+\S+\s+%(\S+)-(\d)-(\S+):')
    link_re = re.compile(r'IF_UP|IF_DOWN|UPDOWN|LINK-\d-|link failure|linkDown|linkUp', re.I)
    fc2_re = re.compile(r'FC2|FC-MAC|fc_mac|FC2-', re.I)
    zone_re = re.compile(r'ZONE|ZONE_MGR|zone-server|DENY', re.I)
    fspf_re = re.compile(r'FSPF|fspf', re.I)
    vsan_re = re.compile(r'VSAN', re.I)
    config_re = re.compile(r'CONFIGURE_CHANGE|CONFIG_CHANGE|SYS-5-CONFIG|configured from|RADIUS-5-CONFIG', re.I)
    facilities = set()
    for line in output.splitlines():
        m = syslog_re.match(line)
        if not m:
            continue
        d["log_total_lines"] += 1
        facility = m.group(1)
        sev = _safe_int(m.group(2))
        if 0 <= sev <= 7:
            d["log_severity_%d" % sev] = d.get("log_severity_%d" % sev, 0) + 1
        # Rename severity keys to match model: log_severity_0_emergency etc.
        facilities.add(facility)
        if fc2_re.search(line):
            d["log_fc2_events"] += 1
        if zone_re.search(line):
            d["log_zone_events"] += 1
        if link_re.search(line):
            d["log_link_events"] += 1
        if fspf_re.search(line):
            d["log_fspf_events"] += 1
        if vsan_re.search(line):
            d["log_vsan_events"] += 1
        if config_re.search(line):
            d["log_config_events"] += 1
    d["log_distinct_facilities"] = len(facilities)
    # Remap severity keys to model names
    sev_names = ["emergency", "alert", "critical", "error", "warning", "notice", "info", "debug"]
    for i, name in enumerate(sev_names):
        d["log_severity_%d_%s" % (i, name)] = d.pop("log_severity_%d" % i, 0)
    return d


# ─── Accounting log parser ───────────────────────────────────────────────────

def parse_accounting_log(output):
    """Parse 'show accounting log' -> {acct_total_entries, acct_config_changes, ...}"""
    total = config_changes = 0
    users = set()
    sources = set()
    config_re = re.compile(
        r'cmd=(?:configure|zone|vsan|interface|fspf|fcns|fcdomain|'
        r'zoneset activate|no zone|feature|policy)', re.I)
    for line in output.splitlines():
        if ":type=" not in line:
            continue
        total += 1
        um = re.search(r':user=(\S+?):', line)
        if um:
            users.add(um.group(1))
        sm = re.search(r':id=(\S+?):', line)
        if sm:
            sources.add(sm.group(1))
        if config_re.search(line):
            config_changes += 1
    return {
        "acct_total_entries": total, "acct_config_changes": config_changes,
        "acct_distinct_users": len(users), "acct_distinct_sources": len(sources),
    }


# ─── Interface counters (aggregate across all ports) ─────────────────────────

def parse_interface_counters_aggregate(output):
    """Parse 'show interface counters brief' or aggregated interface counters output.
    Returns aggregate {intf_ctr_*} across all ports."""
    d = {
        "intf_ctr_input_rate_bps": 0, "intf_ctr_output_rate_bps": 0,
        "intf_ctr_input_frames": 0, "intf_ctr_input_bytes": 0,
        "intf_ctr_output_frames": 0, "intf_ctr_output_bytes": 0,
        "intf_ctr_input_discards": 0, "intf_ctr_input_errors": 0,
        "intf_ctr_crc_fcs": 0, "intf_ctr_unknown_class": 0,
        "intf_ctr_too_long": 0, "intf_ctr_too_short": 0,
        "intf_ctr_output_discards": 0, "intf_ctr_output_errors": 0,
        "intf_ctr_zone_drops": 0, "intf_ctr_fib_drops": 0,
        "intf_ctr_timeout_discards": 0, "intf_ctr_credit_loss": 0,
        "intf_ctr_link_failures": 0, "intf_ctr_sync_losses": 0,
        "intf_ctr_signal_losses": 0, "intf_ctr_input_ols": 0,
        "intf_ctr_output_ols": 0,
    }
    in_input = False
    for line in output.splitlines():
        rm = re.search(r'input rate\s+(\d+)\s+bits/sec', line)
        if rm:
            d["intf_ctr_input_rate_bps"] += _safe_int(rm.group(1))
        rm = re.search(r'output rate\s+(\d+)\s+bits/sec', line)
        if rm:
            d["intf_ctr_output_rate_bps"] += _safe_int(rm.group(1))
        fm = re.match(r'^\s+(\d+)\s+frames input,\s+(\d+)\s+bytes', line)
        if fm:
            d["intf_ctr_input_frames"] += _safe_int(fm.group(1))
            d["intf_ctr_input_bytes"] += _safe_int(fm.group(2))
            in_input = True
            continue
        fm = re.match(r'^\s+(\d+)\s+frames output,\s+(\d+)\s+bytes', line)
        if fm:
            d["intf_ctr_output_frames"] += _safe_int(fm.group(1))
            d["intf_ctr_output_bytes"] += _safe_int(fm.group(2))
            in_input = False
            continue
        dm = re.search(r'(\d+)\s+discards,\s+(\d+)\s+errors(?:,\s+(\d+)\s+CRC)?', line)
        if dm:
            if in_input:
                d["intf_ctr_input_discards"] += _safe_int(dm.group(1))
                d["intf_ctr_input_errors"] += _safe_int(dm.group(2))
                if dm.group(3):
                    d["intf_ctr_crc_fcs"] += _safe_int(dm.group(3))
            else:
                d["intf_ctr_output_discards"] += _safe_int(dm.group(1))
                d["intf_ctr_output_errors"] += _safe_int(dm.group(2))
            continue
        um = re.search(r'(\d+)\s+unknown class,\s+(\d+)\s+too long,\s+(\d+)\s+too short', line)
        if um:
            d["intf_ctr_unknown_class"] += _safe_int(um.group(1))
            d["intf_ctr_too_long"] += _safe_int(um.group(2))
            d["intf_ctr_too_short"] += _safe_int(um.group(3))
            continue
        zm = re.match(r'^\s+(\d+)\s+Zone drops', line, re.I)
        if zm:
            d["intf_ctr_zone_drops"] += _safe_int(zm.group(1))
        fbm = re.match(r'^\s+(\d+)\s+FIB drops', line, re.I)
        if fbm:
            d["intf_ctr_fib_drops"] += _safe_int(fbm.group(1))
        tm = re.search(r'(\d+)\s+timeout discards,\s+(\d+)\s+credit loss', line)
        if tm:
            d["intf_ctr_timeout_discards"] += _safe_int(tm.group(1))
            d["intf_ctr_credit_loss"] += _safe_int(tm.group(2))
        om = re.search(r'(\d+)\s+input OLS', line)
        if om:
            d["intf_ctr_input_ols"] += _safe_int(om.group(1))
        om = re.search(r'(\d+)\s+output OLS', line)
        if om:
            d["intf_ctr_output_ols"] += _safe_int(om.group(1))
        lm = re.search(r'(\d+)\s+link failures,\s+(\d+)\s+sync losses,\s+(\d+)\s+signal losses', line)
        if lm:
            d["intf_ctr_link_failures"] += _safe_int(lm.group(1))
            d["intf_ctr_sync_losses"] += _safe_int(lm.group(2))
            d["intf_ctr_signal_losses"] += _safe_int(lm.group(3))
    return d


_SMA_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

def _parse_sma_timestamp(line):
    """Extract Unix timestamp from a SMA history event line.
    Expected format: '... YYYY Mon DD HH:MM:SS[.mmm] UTC'
    Returns float unix timestamp, or None if unparseable.
    """
    m = re.search(r'(\d{4})\s+([A-Za-z]{3})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})', line)
    if not m:
        return None
    try:
        import calendar as _cal
        year = int(m.group(1))
        mon  = _SMA_MONTH_MAP.get(m.group(2).lower(), 0)
        day  = int(m.group(3))
        hour = int(m.group(4))
        minute = int(m.group(5))
        sec  = int(m.group(6))
        if mon == 0:
            return None
        return float(_cal.timegm((year, mon, day, hour, minute, sec, 0, 0, 0)))
    except Exception:
        return None


def parse_sma_history(output, max_age_seconds=7200):
    """Parse 'show sma history' -> {0: {sma_*}}

    Only counts events within max_age_seconds of now (default 2 hours).
    Historical alarms accumulated over weeks/months must NOT inflate
    the current risk score — only RECENT activity is relevant.
    """
    import time as _t
    now = _t.time()

    d = {
        "sma_total_events": 0,
        "sma_alarm_events": 0,
        "sma_warning_events": 0,
        "sma_falling_events": 0,
        "sma_distinct_counters": 0,
        "sma_distinct_entities": 0,
        "sma_policy_with_events": 0,
    }
    counters = set()
    entities = set()
    policies = set()
    for line in output.splitlines():
        low = line.lower().strip()
        if not low or low.startswith('#') or low.startswith('-'):
            continue
        # Try to identify event lines (contain timestamps like HH:MM:SS)
        if re.search(r'\d{2}:\d{2}:\d{2}', line):
            # Check if the event is recent enough
            event_ts = _parse_sma_timestamp(line)
            if event_ts is not None and (now - event_ts) > max_age_seconds:
                continue  # skip stale historical events
            d["sma_total_events"] += 1
            if "alarm" in low or "rising" in low:
                d["sma_alarm_events"] += 1
            elif "warning" in low:
                d["sma_warning_events"] += 1
            if "falling" in low:
                d["sma_falling_events"] += 1
            # Extract counter/entity/policy if present
            parts = line.split()
            if len(parts) >= 3:
                counters.add(parts[0])
                entities.add(parts[1] if len(parts) > 1 else "")
            if len(parts) >= 4:
                policies.add(parts[-1])
    d["sma_distinct_counters"] = len(counters)
    d["sma_distinct_entities"] = len(entities)
    d["sma_policy_with_events"] = len(policies)
    return {0: d}


def parse_system_resources(output):
    """Parse 'show system resources' -> dict of metrics."""
    d = {}
    for line in output.splitlines():
        low = line.lower().strip()
        # Load average
        m = re.search(r'load\s+average:\s+([\d.]+)', low)
        if m:
            d["mds_load_avg_1m"] = _safe_float(m.group(1))
        m5 = re.search(r'5\s*minute[s]?:\s*([\d.]+)', low)
        if m5:
            d["mds_load_avg_5m"] = _safe_float(m5.group(1))
        m15 = re.search(r'15\s*minute[s]?:\s*([\d.]+)', low)
        if m15:
            d["mds_load_avg_15m"] = _safe_float(m15.group(1))
        # Processes
        m = re.search(r'(\d+)\s+total.*?(\d+)\s+running', low)
        if m:
            d["mds_processes_total"] = _safe_int(m.group(1))
            d["mds_processes_running"] = _safe_int(m.group(2))
        # CPU
        m = re.search(r'cpu\s+states\s*:\s*([\d.]+)%\s*user.*?([\d.]+)%\s*kernel.*?([\d.]+)%\s*idle', low)
        if m:
            user = _safe_float(m.group(1))
            kernel = _safe_float(m.group(2))
            d["mds_cpu_user_pct"] = user
            d["mds_cpu_kernel_pct"] = kernel
            d["mds_cpu_total_used_pct"] = user + kernel
        # Memory
        m = re.search(r'memory.*?(\d+)k\s+total.*?(\d+)k\s+used.*?(\d+)k\s+free', low)
        if m:
            total = _safe_int(m.group(1))
            used = _safe_int(m.group(2))
            free = _safe_int(m.group(3))
            d["mds_mem_total_kb"] = total
            d["mds_mem_used_kb"] = used
            d["mds_mem_free_kb"] = free
            if total > 0:
                d["mds_mem_used_pct"] = 100.0 * used / total
            else:
                d["mds_mem_used_pct"] = 0.0
    return d


def parse_processes_cpu(output):
    """Parse 'show processes cpu' -> {mds_top_proc_cpu_1sec_pct}"""
    max_cpu = 0.0
    for line in output.splitlines():
        # PID  Runtime(ms)  Invoked  uSecs  1Sec  5Sec  ...  Process
        cols = line.split()
        if len(cols) >= 6:
            try:
                cpu_1sec = float(cols[4].rstrip('%'))
                if cpu_1sec > max_cpu:
                    max_cpu = cpu_1sec
            except (ValueError, IndexError):
                pass
    return {"mds_top_proc_cpu_1sec_pct": max_cpu}


def parse_processes_memory(output):
    """Parse 'show processes memory' -> {mds_top_proc_mem_used, mds_proc_mem_headroom_min}"""
    max_mem = 0
    min_headroom = None
    for line in output.splitlines():
        cols = line.split()
        if len(cols) >= 4:
            try:
                mem_used = int(cols[3])
                if mem_used > max_mem:
                    max_mem = mem_used
                # headroom = MemLimit - MemUsed (if MemLimit > 0)
                if len(cols) >= 5:
                    mem_limit = int(cols[4]) if cols[4] != '0' else 0
                    if mem_limit > 0:
                        headroom = mem_limit - mem_used
                        if min_headroom is None or headroom < min_headroom:
                            min_headroom = headroom
            except (ValueError, IndexError):
                pass
    return {
        "mds_top_proc_mem_used": max_mem,
        "mds_proc_mem_headroom_min": min_headroom,
    }


def parse_processes_log(output):
    """Parse 'show processes log' -> {mds_proc_faults_24h}"""
    faults = 0
    now = time.time()
    cutoff = now - 86400  # 24 hours
    for line in output.splitlines():
        low = line.lower().strip()
        if "abnormal" in low or "core" in low:
            faults += 1
    return {"mds_proc_faults_24h": faults}


# ========================== STATEFUL FEATURE ENGINEERING ==========================

class _RollingBuffer(object):
    """Fixed-size ring buffer for rolling statistics. Python 3.5 compatible."""

    def __init__(self, maxlen):
        self._maxlen = maxlen
        self._data = []
        self._pos = 0
        self._full = False

    def append(self, value):
        if self._full:
            self._data[self._pos] = value
        else:
            self._data.append(value)
            if len(self._data) >= self._maxlen:
                self._full = True
        self._pos = (self._pos + 1) % self._maxlen

    def values(self):
        if not self._full:
            return list(self._data)
        # Return in chronological order
        return self._data[self._pos:] + self._data[:self._pos]

    def __len__(self):
        return len(self._data)


# ===================== Rule-based protocol risk floor =====================
# Guarantees nonzero risk when delta/rate features are nonzero, even if the
# ML model outputs 0.  Uses domain-knowledge weights calibrated to real MDS
# FC protocol severity levels.

_PROTOCOL_RISK_SIGNALS = {
    # feature_name: (importance_weight, value_at_severe_risk)
    # FSPF instability
    'fspf_spf_computations_delta':       (4.0, 30.0),
    'fspf_checksum_errors_delta':         (3.0, 10.0),
    'fspf_tx_retransmitted_lsu_delta':    (3.0, 15.0),
    'fspf_rx_error_packets_delta':        (3.0, 15.0),
    'fspf_adjacency_instability_5m':      (4.0, 10.0),
    'fspf_spf_rate_5m':                   (3.5, 50.0),
    'fspf_spf_sustained_3poll':           (5.0, 1.0),
    'fspf_dead_interval_rate_5m':         (3.0, 10.0),
    'fspf_error_rate_5m':                 (3.0, 20.0),
    # RSCN storms
    'rscn_rscn_sent_delta':               (2.5, 200.0),
    'rscn_sw_rscn_sent_delta':            (2.5, 200.0),
    'rscn_total_sent_rate_5m':            (3.0, 50.0),
    # FCNS errors
    'fcns_reject_responses_sent_delta':   (3.0, 30.0),
    'fcns_reject_rate_5m':                (3.0, 50.0),
    'fcns_dereg_rate_5m':                 (2.0, 50.0),
    # Zone issues
    'zone_merge_rejects_sent_delta':      (4.0, 5.0),
    'zone_merge_rejects_recvd_delta':     (3.5, 5.0),
    'zone_merge_activity_5m':             (3.0, 10.0),
    'zone_reject_rate_5m':                (3.0, 10.0),
    # FCDomain
    'fcdomain_instability_5m':            (3.5, 10.0),
    'fcdomain_disruptive_reconfigs_delta': (4.0, 5.0),
    'fcdomain_principal_switch_selections_delta': (3.5, 5.0),
    # FC2 drops
    'fc2_drop_rate_5m':                   (2.0, 5000.0),
    'fc2_total_txdrop_delta':             (1.5, 1000.0),
    'fc2_total_rxdrop_delta':             (1.5, 1000.0),
    'fc2_very_bad_frames_rx_delta':       (2.5, 10.0),
    # FLOGI churn
    'flogi_churn_rate_5m':                (3.0, 2.0),
    # Link errors
    'link_flap_rate_5m':                  (2.5, 5.0),
    'intf_error_rate_5m':                 (2.0, 5.0),
    # Logging (log_error_burst_5m is a rate; log_severity_* are raw counts
    # from 'show logging last 500' — thresholds reflect that scale)
    'log_error_burst_5m':                 (2.0, 20.0),
    'log_severity_2_critical':            (2.0, 50.0),
    'log_severity_1_alert':               (3.0, 20.0),
}


def _protocol_risk_floor(raw_features):
    """Rule-based risk from raw feature dict.  Returns 0.0 when all signals are zero."""
    import math
    weighted_sum = 0.0
    total_weight = 0.0
    max_norm = 0.0
    n_active = 0

    for feat, (weight, severe_thr) in _PROTOCOL_RISK_SIGNALS.items():
        val = _safe_float(raw_features.get(feat, 0))
        if val <= 0:
            continue
        normalized = val / severe_thr
        weighted_sum += weight * normalized
        total_weight += weight
        if normalized > max_norm:
            max_norm = normalized
        n_active += 1

    if n_active == 0:
        return 0.0

    avg_signal = weighted_sum / total_weight
    # Boost when multiple independent risk signals fire simultaneously
    multi_boost = min(2.0, 1.0 + 0.15 * max(0, n_active - 1))
    combined = (0.5 * avg_signal + 0.5 * max_norm) * multi_boost
    # Sigmoid: combined ~0.05->3%, ~0.5->35%, ~1.0->73%, ~1.5->90%
    risk = 1.0 / (1.0 + math.exp(-3.5 * (combined - 0.7)))
    return max(0.0, min(1.0, risk))


class ProtocolHealthCollector(object):
    """
    Collects protocol metrics via cli.cli(), computes deltas and rolling
    features, z-scores, and runs the protocol_health ML model.

    Maintains per-host state for delta computation across polls.
    """

    # Cumulative counters that need delta computation
    _CUMULATIVE_KEYS = [
        "fcns_registration_requests_received",
        "fcns_deregistration_requests_received",
        "fcns_reject_responses_sent",
        "fcns_rscns_received",
        "fcns_rscns_sent",
        "fcns_queries_received",
        "fcns_queries_sent",
        "rscn_scr_received",
        "rscn_scr_acc_sent",
        "rscn_scr_rjt_sent",
        "rscn_sw_rscn_sent",
        "rscn_sw_rscn_received",
        "rscn_sw_rscn_acc_sent",
        "rscn_sw_rscn_acc_received",
        "rscn_sw_rscn_rjt_sent",
        "rscn_sw_rscn_rjt_received",
        "rscn_rscn_sent",
        "rscn_rscn_received",
        "rscn_rscn_acc_sent",
        "rscn_rscn_acc_received",
        "rscn_rscn_rjt_sent",
        "rscn_rscn_rjt_received",
        "rscn_cswr_sent",
        "rscn_cswr_received",
        "rscn_cswr_acc_sent",
        "rscn_cswr_acc_received",
        "rscn_cswr_rjt_sent",
        "rscn_cswr_rjt_received",
        "rscn_cswr_rjt_not_sent",
        "fspf_spf_computations",
        "fspf_tx_retransmitted_lsu",
        "fspf_rx_error_packets",
        "fspf_checksum_errors",
        "fspf_tx_hello",
        "fspf_rx_hello",
        "fspf_tx_lsu",
        "fspf_rx_lsu",
        "fspf_tx_lsa",
        "fspf_rx_lsa",
        "fspf_nbr_state_transitions",
        "fspf_dead_interval_expiry",
        "fspf_lsdb_change_count",
        "fspf_retransmit_count",
        "fspf_intf_rx_hello_total",
        "fspf_intf_tx_hello_total",
        "fspf_intf_dead_expiry_total",
        "fspf_intf_rx_error_total",
        "fcdomain_disruptive_reconfigs",
        "fcdomain_non_disruptive_reconfigs",
        "fcdomain_principal_switch_selections",
        "fcdomain_local_was_principal",
        "zone_rscn_sent",
        "zone_change_requests_sent",
        "zone_change_requests_recvd",
        "zone_change_rejects_sent",
        "zone_change_rejects_recvd",
        "zone_merge_requests_sent",
        "zone_merge_requests_recvd",
        "zone_merge_accepts_sent",
        "zone_merge_accepts_recvd",
        "zone_merge_rejects_sent",
        "zone_merge_rejects_recvd",
    ]

    # Switch-level cumulative counters — NOT per-VSAN.
    # These are collected AFTER _aggregate_vsans, so deltas are computed
    # separately in _compute_switch_level_deltas (not in _compute_deltas_and_derived).
    _SWITCH_CUMULATIVE_KEYS = [
        # FC2 cumulative (switch-level, no per-VSAN)
        "fc2_total_txpkts",
        "fc2_total_rxpkts",
        "fc2_total_txdrop",
        "fc2_total_rxdrop",
        "fc2_total_txerr",
        "fc2_very_bad_frames_rx",
        "fc2_drop_total_txdrop",
        "fc2_drop_total_rxdrop",
        "fc2_drop_total_txerr",
        # Interface counters (aggregate)
        "intf_ctr_input_frames",
        "intf_ctr_input_bytes",
        "intf_ctr_output_frames",
        "intf_ctr_output_bytes",
        "intf_ctr_input_discards",
        "intf_ctr_input_errors",
        "intf_ctr_crc_fcs",
        "intf_ctr_unknown_class",
        "intf_ctr_too_long",
        "intf_ctr_too_short",
        "intf_ctr_output_discards",
        "intf_ctr_output_errors",
        "intf_ctr_zone_drops",
        "intf_ctr_fib_drops",
        "intf_ctr_timeout_discards",
        "intf_ctr_credit_loss",
        "intf_ctr_link_failures",
        "intf_ctr_sync_losses",
        "intf_ctr_signal_losses",
        "intf_ctr_input_ols",
        "intf_ctr_output_ols",
        # Accounting cumulative
        "acct_total_entries",
        "acct_config_changes",
    ]

    # Gauge keys that are used directly (no delta)
    _GAUGE_KEYS = [
        "flogi_total",
        "flogi_distinct_port_names",
        "flogi_distinct_node_names",
        "flogi_interfaces_with_logins",
        "flogi_max_per_interface",
        "fcns_total_entries",
        "rscn_scr_entries",
        "fspf_operational_up",
        "fspf_lsr_count",
        "fspf_lsr_maxage",
        "fspf_intf_count",
        "fspf_intf_full_count",
        "fspf_intf_cost_min",
        "fspf_intf_cost_max",
        "fspf_intf_distinct_neighbor_count",
        "fspf_db_domain_count",
        "fspf_db_total_links",
        "fspf_db_path_diversity",
        "fspf_db_distinct_neighbors",
        "fspf_local_domain_id",
        "fcdomain_free_fcids",
        "fcdomain_assigned_fcids",
        "fcdomain_reserved_fcids",
        "sma_total_events",
        "sma_alarm_events",
        "sma_warning_events",
        "sma_falling_events",
        "sma_distinct_counters",
        "sma_distinct_entities",
        "sma_policy_with_events",
        "zone_member_count",
        "zone_active_zone_count",
        # FC2 gauges
        "fc2_port_total",
        "fc2_port_up",
        "fc2_port_down",
        "fc2_flogi_entry_count",
        "fc2_flogi_distinct_vsans",
        "fc2_vsan_total",
        "fc2_vsan_active",
        "fc2_drop_port_count",
    ]

    # Config keys (static)
    _CONFIG_KEYS = [
        "fcdomain_state_stable",
        "fcdomain_distribution_enabled",
        "fcdomain_is_principal",
        "zone_default_permit",
        "zone_active_db_available",
        "zone_mode_enhanced",
        "zone_distribute_full",
        "zone_full_db_bytes",
        "zone_active_db_bytes",
        "zone_full_db_zones",
        "zone_active_db_zones",
        "zone_full_db_zonesets",
        "sma_policy_active",
    ]

    def __init__(self, poll_interval_sec=120):
        self._poll_interval = poll_interval_sec
        self._prev_counters = {}      # {vsan: {key: value}}
        self._prev_flogi = {}         # {vsan: flogi_total}
        self._flogi_history = _RollingBuffer(3)  # for 3-poll change
        self._spf_delta_history = _RollingBuffer(3)  # for sustained SPF check
        self._config_cache = {}       # static config per vsan
        self._config_last_poll = 0
        self._config_cadence = 3600   # refresh config every hour
        self._poll_count = 0
        self._last_aggregated = {}    # last VSAN-aggregated raw metrics

    def collect_and_score(self, external_features=None):
        """
        Full pipeline: collect CLI data -> parse -> aggregate VSANs ->
        compute deltas -> rolling features -> z-score -> ML score.

        Args:
            external_features: optional dict of features from other collectors
                (e.g. sysres mds_* features) to merge before z-scoring.

        Returns:
            dict with keys:
                protocol_risk: float 0-1 (calibrated P(abnormal))
                protocol_health: float 0-1 (1 - risk)
                raw_features: dict of raw feature values
                z_features: list of z-scored features
                poll_count: int
        """
        self._poll_count += 1

        # Discover VSANs
        vsan_output = _cli("show vsan")
        vsans = parse_show_vsan(vsan_output)
        if not vsans:
            vsans = [1]  # fallback

        # Collect per-VSAN dynamic metrics
        vsan_metrics = {}
        for vid in vsans:
            vsan_metrics[vid] = {}

        # Global commands (multi-VSAN output)
        flogi_raw = _cli("show flogi database")
        flogi_data = parse_flogi_database(flogi_raw)
        for vid, d in flogi_data.items():
            if vid in vsan_metrics:
                vsan_metrics[vid].update(d)

        fcns_db_raw = _cli("show fcns database")
        fcns_db_data = parse_fcns_database(fcns_db_raw)
        for vid, d in fcns_db_data.items():
            if vid in vsan_metrics:
                vsan_metrics[vid].update(d)

        fcns_stats_raw = _cli("show fcns statistics")
        fcns_stats_data = parse_fcns_statistics(fcns_stats_raw)
        for vid, d in fcns_stats_data.items():
            if vid in vsan_metrics:
                vsan_metrics[vid].update(d)

        fcdomain_stats_raw = _cli("show fcdomain statistics")
        fcdomain_stats_data = parse_fcdomain_statistics(fcdomain_stats_raw)
        for vid, d in fcdomain_stats_data.items():
            if vid in vsan_metrics:
                vsan_metrics[vid].update(d)

        sma_raw = _cli("show sma history")
        sma_data = parse_sma_history(sma_raw)
        # SMA is switch-wide, apply to all VSANs
        for vid in vsans:
            vsan_metrics[vid].update(sma_data.get(0, {}))

        # Per-VSAN commands
        for vid in vsans:
            rscn_scr = _cli("show rscn scr-table vsan %d" % vid)
            vsan_metrics[vid].update(parse_rscn_scr_table(rscn_scr, vid).get(vid, {}))

            rscn_stats = _cli("show rscn statistics vsan %d" % vid)
            vsan_metrics[vid].update(parse_rscn_statistics(rscn_stats, vid).get(vid, {}))

            fspf = _cli("show fspf vsan %d" % vid)
            vsan_metrics[vid].update(parse_fspf(fspf, vid).get(vid, {}))

            fspf_stats = _cli("show fspf statistics vsan %d" % vid)
            vsan_metrics[vid].update(parse_fspf_statistics(fspf_stats, vid).get(vid, {}))

            # FSPF interface and database for topology/neighbor features
            fspf_intf_raw = _cli("show fspf interface vsan %d" % vid)
            fspf_intf_data = parse_fspf_interface(fspf_intf_raw, vid)
            vsan_metrics[vid].update(fspf_intf_data.get(vid, {}))

            fspf_db_raw = _cli("show fspf database vsan %d" % vid)
            fspf_db_data = parse_fspf_database(fspf_db_raw, vid)
            vsan_metrics[vid].update(fspf_db_data.get(vid, {}))

            fcdomain_addr = _cli("show fcdomain address-allocation vsan %d" % vid)
            vsan_metrics[vid].update(parse_fcdomain_address_allocation(fcdomain_addr, vid).get(vid, {}))

            zone_stats = _cli("show zone statistics vsan %d" % vid)
            vsan_metrics[vid].update(parse_zone_statistics(zone_stats, vid).get(vid, {}))

            zoneset_active = _cli("show zoneset active vsan %d" % vid)
            vsan_metrics[vid].update(parse_zone_member_count(zoneset_active, vid).get(vid, {}))

        # Config commands (refresh infrequently)
        now = time.time()
        if (now - self._config_last_poll) >= self._config_cadence or not self._config_cache:
            self._config_last_poll = now
            zone_status_raw = _cli("show zone status")
            zone_status = parse_zone_status(zone_status_raw)

            fcdomain_status_raw = _cli("show fcdomain status")
            fcdomain_status_data = parse_fcdomain_status(fcdomain_status_raw)

            sma_policy_raw = _cli("show sma policy active")
            sma_policy_active = 1 if re.search(r'threshold-monitor', sma_policy_raw, re.I) else 0

            for vid in vsans:
                fcdomain_v = _cli("show fcdomain vsan %d" % vid)
                fcdomain_data = parse_fcdomain_vsan(fcdomain_v, vid)
                self._config_cache.setdefault(vid, {})
                self._config_cache[vid].update(fcdomain_data.get(vid, {}))
                self._config_cache[vid].update(zone_status.get(vid, {}))
                self._config_cache[vid].update(fcdomain_status_data)
                self._config_cache[vid]["sma_policy_active"] = sma_policy_active
        # Merge config into per-vsan metrics
        for vid in vsans:
            vsan_metrics[vid].update(self._config_cache.get(vid, {}))

        # ---- Aggregate across VSANs ----
        agg = self._aggregate_vsans(vsan_metrics, vsans)

        # ---- Compute deltas from previous poll ----
        raw_features = self._compute_deltas_and_derived(agg, vsans)

        # ---- Switch-level features (not per-VSAN) ----
        intf_brief_raw = _cli("show interface brief")
        intf_brief_features = parse_interface_brief(intf_brief_raw)
        raw_features.update(intf_brief_features)

        # Environment (temperature, fan, power)
        env_temp_raw = _cli("show environment temperature")
        raw_features.update(parse_environment_temperature(env_temp_raw))
        env_fan_raw = _cli("show environment fan")
        raw_features.update(parse_environment_fan(env_fan_raw))
        env_power_raw = _cli("show environment power")
        raw_features.update(parse_environment_power(env_power_raw))

        # Module status
        module_raw = _cli("show module")
        raw_features.update(parse_module(module_raw))

        # CPU history
        cpu_hist_raw = _cli("show processes cpu history")
        raw_features.update(parse_processes_cpu_history(cpu_hist_raw))

        # FC2 subsystem
        fc2_brief_raw = _cli("show fc2 port brief")
        fc2_brief = parse_fc2_port_brief(fc2_brief_raw)
        # FC2 gauge keys go into agg for aggregate; cumulative keys via raw deltas
        for k in ("fc2_port_total", "fc2_port_up", "fc2_port_down",
                   "fc2_total_txpkts", "fc2_total_rxpkts", "fc2_total_txdrop",
                   "fc2_total_rxdrop", "fc2_total_txerr", "fc2_very_bad_frames_rx"):
            raw_features[k] = fc2_brief.get(k, 0)

        fc2_drops_raw = _cli("show fc2 port drops")
        fc2_drops = parse_fc2_port_drops(fc2_drops_raw)
        for k in ("fc2_drop_port_count", "fc2_drop_total_txdrop",
                   "fc2_drop_total_rxdrop", "fc2_drop_total_txerr"):
            raw_features[k] = fc2_drops.get(k, 0)

        fc2_flogi_raw = _cli("show fc2 flogi")
        fc2_flogi = parse_fc2_flogi(fc2_flogi_raw)
        raw_features.update(fc2_flogi)

        fc2_vsan_raw = _cli("show fc2 vsan")
        fc2_vsan = parse_fc2_vsan(fc2_vsan_raw)
        raw_features.update(fc2_vsan)

        # Logging (last 500 lines)
        log_raw = _cli("show logging last 500")
        raw_features.update(parse_logging_last(log_raw))

        # Accounting log
        acct_raw = _cli("show accounting log")
        acct_data = parse_accounting_log(acct_raw)
        for k in ("acct_total_entries", "acct_config_changes",
                   "acct_distinct_users", "acct_distinct_sources"):
            raw_features[k] = acct_data.get(k, 0)

        # Interface counters (aggregate across all ports)
        intf_ctr_raw = _cli("show interface counters")
        intf_ctr = parse_interface_counters_aggregate(intf_ctr_raw)
        raw_features.update(intf_ctr)

        # Derived zone config features from config_cache
        zone_cfg = self._config_cache.get(vsans[0], {}) if vsans else {}
        raw_features["zone_merge_status_ok"] = 1.0 if zone_cfg.get("zone_mode_enhanced", 0) else 0.0
        raw_features["zone_distribution_ok"] = 1.0 if zone_cfg.get("zone_distribute_full", 0) else 0.0

        # ---- Merge external features (cross-injected from other collectors) ----
        if external_features:
            raw_features.update(external_features)

        # BB credit defaults — per-port CLIs too expensive, set safe defaults
        # Can be overridden by external_features from mds_ai_custom per-port loop
        up_ports = _safe_float(raw_features.get("intf_brief_up_ports", 0))
        raw_features.setdefault("intf_bb_tx_credit", 32.0 * up_ports)
        raw_features.setdefault("intf_bb_rx_credit", 32.0 * up_ports)
        raw_features.setdefault("intf_bb_rx_remaining", 32.0 * up_ports)
        raw_features.setdefault("intf_bb_tx_remaining", 32.0 * up_ports)
        raw_features.setdefault("intf_bb_tx_lp_remaining", 32.0 * up_ports)
        raw_features.setdefault("intf_bb_is_up", up_ports)
        raw_features.setdefault("intf_bb_perf_buffers", 0.0)

        # ---- Compute deltas for switch-level cumulative keys ----
        # FC2, interface counters, and accounting keys are NOT per-VSAN,
        # so they were not in _aggregate_vsans / _compute_deltas_and_derived.
        # Compute their deltas now that their raw values are in raw_features.
        self._compute_switch_level_deltas(raw_features)

        self._last_aggregated = dict(raw_features)

        # ---- Z-score and ML score ----
        if _protocol_logic is None:
            return {
                "protocol_risk": 0.0,
                "protocol_health": 1.0,
                "raw_features": raw_features,
                "z_features": [],
                "poll_count": self._poll_count,
                "model_available": False,
            }

        # Fix C: suppress first poll — deltas are all zero (baseline),
        # which produces a misleadingly healthy score.
        if self._poll_count <= 1:
            return {
                "protocol_risk": 0.0,
                "protocol_health": 1.0,
                "raw_features": raw_features,
                "z_features": [],
                "poll_count": self._poll_count,
                "model_available": True,
                "warmup": True,
            }

        # Mask placeholder-NORM_PARAMS features before z-scoring.
        # These have mean=0/std=1, so raw values pass through as z-scores,
        # causing ML explosion (e.g. log_severity_2_critical=34 -> z=34 -> ML=1.0).
        # The rule-based floor still uses the original raw_features.
        if _PROTOCOL_ML_PLACEHOLDER_FEATS:
            ml_raw = {k: (0.0 if k in _PROTOCOL_ML_PLACEHOLDER_FEATS else v)
                      for k, v in raw_features.items()}
        else:
            ml_raw = raw_features

        z_vals = _protocol_logic.z_score_features(ml_raw)
        ml_risk = _protocol_logic.score(z_vals)

        # If calibration crushes to zero, try uncalibrated raw score.
        if ml_risk <= 0.0 and hasattr(_protocol_logic, 'score_raw'):
            risk_raw = _protocol_logic.score_raw(z_vals)
            if risk_raw > 0.0:
                ml_risk = risk_raw

        # Rule-based floor: guarantees nonzero risk when protocol
        # degradation signals are present, even if ML produces 0.
        rule_risk = _protocol_risk_floor(raw_features)
        risk = max(ml_risk, rule_risk)

        # Build top-signals breakdown for display when risk is high.
        top_signals = []
        for _f, (_w, _t) in _PROTOCOL_RISK_SIGNALS.items():
            _v = _safe_float(raw_features.get(_f, 0))
            if _v > 0:
                top_signals.append((_v / _t, _f, _v, _t))
        top_signals.sort(reverse=True)

        return {
            "protocol_risk": float(risk),
            "protocol_health": max(0.0, min(1.0, 1.0 - float(risk))),
            "raw_features": raw_features,
            "z_features": z_vals,
            "poll_count": self._poll_count,
            "model_available": True,
            "ml_risk": float(ml_risk),
            "rule_risk": float(rule_risk),
            "top_signals": top_signals,  # [(norm_score, feat, raw_val, threshold), ...]
        }

    def _aggregate_vsans(self, vsan_metrics, vsans):
        """Aggregate per-VSAN metrics to switch level using SUM for counters, MAX for gauges."""
        agg = {}
        # Counters: SUM across VSANs
        sum_keys = set(self._CUMULATIVE_KEYS)
        # Gauges: SUM for counts, MAX for operational state, SUM for SMA
        for key in (self._GAUGE_KEYS + self._CUMULATIVE_KEYS + self._CONFIG_KEYS):
            total = 0.0
            for vid in vsans:
                val = _safe_float(vsan_metrics.get(vid, {}).get(key, 0))
                total += val
            agg[key] = total

        # Special: fspf_operational_up = 1 if ANY vsan has it up
        any_up = 0
        for vid in vsans:
            if _safe_int(vsan_metrics.get(vid, {}).get("fspf_operational_up", 0)):
                any_up = 1
                break
        agg["fspf_operational_up"] = any_up

        # Config: fcdomain_state_stable = 1 if ALL vsans are stable
        all_stable = 1
        for vid in vsans:
            if not _safe_int(vsan_metrics.get(vid, {}).get("fcdomain_state_stable", 1)):
                all_stable = 0
                break
        agg["fcdomain_state_stable"] = all_stable

        # Config: zone_active_db_available = 1 if ANY vsan has active DB
        any_active = 0
        for vid in vsans:
            if _safe_int(vsan_metrics.get(vid, {}).get("zone_active_db_available", 0)):
                any_active = 1
                break
        agg["zone_active_db_available"] = any_active

        return agg

    def _compute_deltas_and_derived(self, agg, vsans):
        """Compute deltas for cumulative counters and derived rolling features."""
        raw = {}

        # Copy gauge keys directly
        for key in self._GAUGE_KEYS:
            raw[key] = _safe_float(agg.get(key, 0))

        # Copy config keys
        for key in self._CONFIG_KEYS:
            raw[key] = _safe_float(agg.get(key, 0))

        # Compute deltas for cumulative counters
        for key in self._CUMULATIVE_KEYS:
            current = _safe_float(agg.get(key, 0))
            prev = _safe_float(self._prev_counters.get(key, 0))
            if self._poll_count <= 1:
                delta = 0.0
            else:
                delta = max(0.0, current - prev)
            raw[key + "_delta"] = delta
            self._prev_counters[key] = current

        # ---- Derived / rolling features ----
        poll_sec = float(self._poll_interval)
        window_5m = 300.0  # 5 minutes

        # Rates (events per 5 minutes)
        def _rate_5m(delta):
            return delta * (window_5m / poll_sec) if poll_sec > 0 else 0.0

        raw["fspf_spf_rate_5m"] = _rate_5m(raw.get("fspf_spf_computations_delta", 0))
        raw["fspf_error_rate_5m"] = _rate_5m(raw.get("fspf_rx_error_packets_delta", 0) + raw.get("fspf_checksum_errors_delta", 0))
        raw["rscn_total_sent_rate_5m"] = _rate_5m(
            raw.get("rscn_sw_rscn_sent_delta", 0) +
            raw.get("rscn_sw_rscn_acc_sent_delta", 0) +
            raw.get("rscn_sw_rscn_rjt_sent_delta", 0)
        )
        raw["zone_reject_rate_5m"] = _rate_5m(
            raw.get("zone_change_rejects_recvd_delta", 0) +
            raw.get("zone_merge_rejects_recvd_delta", 0) +
            raw.get("zone_merge_rejects_sent_delta", 0)
        )
        raw["fcns_reject_rate_5m"] = _rate_5m(raw.get("fcns_reject_responses_sent_delta", 0))
        raw["rscn_device_rscn_rate_5m"] = _rate_5m(
            raw.get("rscn_rscn_sent_delta", 0) +
            raw.get("rscn_rscn_received_delta", 0)
        )
        raw["fcns_query_rate_5m"] = _rate_5m(
            raw.get("fcns_queries_received_delta", 0) +
            raw.get("fcns_queries_sent_delta", 0)
        )
        raw["fcns_rscn_rate_5m"] = _rate_5m(
            raw.get("fcns_rscns_received_delta", 0) +
            raw.get("fcns_rscns_sent_delta", 0)
        )
        raw["fspf_intf_hello_rate_5m"] = _rate_5m(
            raw.get("fspf_intf_rx_hello_total_delta", 0) +
            raw.get("fspf_intf_tx_hello_total_delta", 0)
        )

        # FLOGI change over 3 polls
        current_flogi = raw.get("flogi_total", 0)
        self._flogi_history.append(current_flogi)
        hist = self._flogi_history.values()
        if len(hist) >= 3:
            raw["flogi_change_3poll"] = hist[-1] - hist[0]
        else:
            raw["flogi_change_3poll"] = 0

        # FSPF SPF sustained (>0 in ALL of last 3 polls)
        spf_delta = raw.get("fspf_spf_computations_delta", 0)
        self._spf_delta_history.append(1 if spf_delta > 0 else 0)
        spf_hist = self._spf_delta_history.values()
        raw["fspf_spf_sustained_3poll"] = 1 if (len(spf_hist) >= 3 and all(v > 0 for v in spf_hist[-3:])) else 0

        # Instability composites
        raw["fcdomain_instability_5m"] = _rate_5m(
            raw.get("fcdomain_disruptive_reconfigs_delta", 0) +
            raw.get("fcdomain_non_disruptive_reconfigs_delta", 0) +
            raw.get("fcdomain_principal_switch_selections_delta", 0)
        )
        raw["flogi_churn_rate_5m"] = _rate_5m(abs(raw.get("flogi_change_3poll", 0)))
        raw["fcns_flogi_delta"] = abs(raw.get("fcns_total_entries", 0) - raw.get("flogi_total", 0))
        raw["fspf_adjacency_instability_5m"] = _rate_5m(
            raw.get("fspf_nbr_state_transitions_delta", 0) +
            raw.get("fspf_dead_interval_expiry_delta", 0)
        )
        raw["fspf_dead_interval_rate_5m"] = _rate_5m(raw.get("fspf_dead_interval_expiry_delta", 0))
        raw["fspf_lsdb_change_rate_5m"] = _rate_5m(raw.get("fspf_lsdb_change_count_delta", 0))
        raw["fcns_dereg_rate_5m"] = _rate_5m(raw.get("fcns_deregistration_requests_received_delta", 0))
        raw["zone_merge_activity_5m"] = _rate_5m(
            raw.get("zone_merge_requests_recvd_delta", 0) +
            raw.get("zone_merge_requests_sent_delta", 0) +
            raw.get("zone_merge_rejects_recvd_delta", 0) +
            raw.get("zone_merge_rejects_sent_delta", 0)
        )

        # ---- New derived features from added CLIs ----
        raw["rscn_reject_rate_5m"] = _rate_5m(
            raw.get("rscn_rscn_rjt_sent_delta", 0) +
            raw.get("rscn_rscn_rjt_received_delta", 0) +
            raw.get("rscn_sw_rscn_rjt_sent_delta", 0) +
            raw.get("rscn_sw_rscn_rjt_received_delta", 0)
        )
        raw["intf_error_rate_5m"] = 0.0  # recomputed by _compute_switch_level_deltas
        raw["link_flap_rate_5m"] = 0.0  # recomputed by _compute_switch_level_deltas
        raw["fc2_drop_rate_5m"] = 0.0   # recomputed by _compute_switch_level_deltas
        raw["log_error_burst_5m"] = _rate_5m(
            raw.get("log_severity_2_critical", 0) +
            raw.get("log_severity_3_error", 0)
        ) if self._poll_count > 1 else 0.0

        # Self-explanatory composites from training data
        raw["fspf_adjacency_ratio"] = (
            float(raw.get("fspf_db_total_links", 0)) /
            float(raw.get("fspf_db_domain_count", 1))
            if raw.get("fspf_db_domain_count", 0) > 0 else 0.0
        )
        # module_health_pct: fraction of modules active
        mod_total = _safe_float(raw.get("module_total", 0))
        raw["module_health_pct"] = (
            100.0 * _safe_float(raw.get("module_active", 0)) / mod_total
            if mod_total > 0 else 100.0
        )
        # power_margin_pct
        power_cap = _safe_float(raw.get("env_power_capacity_w", 0))
        power_alloc = _safe_float(raw.get("env_power_allocated_w", 0))
        raw["power_margin_pct"] = (
            100.0 * (power_cap - power_alloc) / power_cap
            if power_cap > 0 else 100.0
        )
        # env_temp_delta: how much the hottest sensor changed
        # (placeholder: just use current margin as proxy since we lack previous)
        raw["env_temp_delta"] = 0.0
        # mem_pressure_pct (from external sysres if available)
        raw.setdefault("mem_pressure_pct", raw.get("mds_mem_used_pct", 0.0))
        # cpu_load_trend_5m (from sysres if available, else from cpu_history)
        raw.setdefault("cpu_load_trend_5m", raw.get("cpu_history_5m_avg_pct", 0.0))
        # sfp_rx_degraded_3poll placeholder (needs SFP cross-inject history)
        raw.setdefault("sfp_rx_degraded_3poll", 0)
        # zone hard/smart zoning
        raw.setdefault("zone_hard_zoning_enabled", 0)
        raw.setdefault("zone_smart_zoning_enabled", 0)
        # sys health composites
        mod_failed = _safe_float(raw.get("module_failed", 0))
        diag_fail = _safe_float(raw.get("module_diag_fail", 0))
        raw["sys_health_all_ok"] = 1 if mod_failed == 0 and diag_fail == 0 else 0
        raw["sys_health_running"] = 1  # if we got here, the switch is alive
        raw["sys_health_test_count"] = _safe_float(raw.get("module_diag_pass", 0)) + diag_fail
        # system_uptime_seconds (from sysres external or 0)
        raw.setdefault("system_uptime_seconds", 0)

        return raw

    def _compute_switch_level_deltas(self, raw_features):
        """Compute deltas for switch-level cumulative keys (fc2, intf_ctr, acct).

        These keys are NOT per-VSAN, so they bypass _aggregate_vsans and
        _compute_deltas_and_derived.  This method must be called AFTER the
        switch-level parser results have been merged into raw_features.
        """
        poll_sec = float(self._poll_interval)
        window_5m = 300.0

        def _rate_5m(delta):
            return delta * (window_5m / poll_sec) if poll_sec > 0 else 0.0

        for key in self._SWITCH_CUMULATIVE_KEYS:
            current = _safe_float(raw_features.get(key, 0))
            prev = _safe_float(self._prev_counters.get(key, 0))
            if self._poll_count <= 1:
                delta = 0.0
            else:
                delta = max(0.0, current - prev)
            raw_features[key + "_delta"] = delta
            self._prev_counters[key] = current

        # Recompute derived rates that depend on switch-level deltas
        raw_features["intf_error_rate_5m"] = _rate_5m(
            raw_features.get("intf_ctr_input_errors_delta", 0) +
            raw_features.get("intf_ctr_output_errors_delta", 0) +
            raw_features.get("intf_ctr_crc_fcs_delta", 0)
        )
        raw_features["link_flap_rate_5m"] = _rate_5m(
            raw_features.get("intf_ctr_link_failures_delta", 0) +
            raw_features.get("intf_ctr_sync_losses_delta", 0) +
            raw_features.get("intf_ctr_signal_losses_delta", 0)
        )
        raw_features["fc2_drop_rate_5m"] = _rate_5m(
            raw_features.get("fc2_total_txdrop_delta", 0) +
            raw_features.get("fc2_total_rxdrop_delta", 0) +
            raw_features.get("fc2_total_txerr_delta", 0)
        )


class SystemResourcesCollector(object):
    """
    Collects system resource metrics via cli.cli(), computes derived
    features (slopes, deltas, sustained-high), z-scores, and runs the
    system_resources ML model.
    """

    def __init__(self, poll_interval_sec=60):
        self._poll_interval = poll_interval_sec
        self._cpu_history = _RollingBuffer(10)    # ~10 minutes of CPU
        self._mem_free_history = _RollingBuffer(30)  # ~30 minutes of mem_free
        self._poll_count = 0
        self._prev_cpu = None
        self._prev_kernel = None
        self._sustained_count = 0
        self._sustained_threshold = 60.0  # CPU% above this is "sustained high"

    def collect_and_score(self):
        """
        Full pipeline: CLI -> parse -> derive features -> z-score -> ML.

        Returns:
            dict with keys:
                sysres_risk: float 0-1
                sysres_health: float 0-1
                raw_features: dict
                poll_count: int
        """
        self._poll_count += 1

        # Collect system resources
        sysres_raw = _cli("show system resources")
        sysres = parse_system_resources(sysres_raw)

        # Collect processes (less frequently -- every 5th poll)
        proc_cpu = {}
        proc_mem = {}
        proc_log = {}
        if self._poll_count % 5 == 1 or self._poll_count <= 1:
            proc_cpu_raw = _cli("show processes cpu")
            proc_cpu = parse_processes_cpu(proc_cpu_raw)

            proc_mem_raw = _cli("show processes memory")
            proc_mem = parse_processes_memory(proc_mem_raw)

        if self._poll_count % 15 == 1 or self._poll_count <= 1:
            proc_log_raw = _cli("show processes log")
            proc_log = parse_processes_log(proc_log_raw)

        # Build raw feature dict — all 24 features expected by system_resources_logic.py
        raw = {}
        raw["mds_cpu_total_used_pct"] = _safe_float(sysres.get("mds_cpu_total_used_pct", 0))
        raw["mds_cpu_user_pct"] = _safe_float(sysres.get("mds_cpu_user_pct", 0))
        raw["mds_cpu_kernel_pct"] = _safe_float(sysres.get("mds_cpu_kernel_pct", 0))
        raw["mds_cpu_idle_pct"] = max(0.0, 100.0 - raw["mds_cpu_total_used_pct"])
        raw["mds_load_avg_1m"] = _safe_float(sysres.get("mds_load_avg_1m", 0))
        raw["mds_load_avg_5m"] = _safe_float(sysres.get("mds_load_avg_5m", 0))
        raw["mds_load_avg_15m"] = _safe_float(sysres.get("mds_load_avg_15m", 0))
        raw["mds_processes_total"] = _safe_float(sysres.get("mds_processes_total", 0))
        raw["mds_processes_running"] = _safe_float(sysres.get("mds_processes_running", 0))
        raw["mds_mem_used_pct"] = _safe_float(sysres.get("mds_mem_used_pct", 0))
        raw["mds_mem_total_kb"] = _safe_float(sysres.get("mds_mem_total_kb", 0))
        raw["mds_mem_used_kb"] = _safe_float(sysres.get("mds_mem_used_kb", 0))
        raw["mds_mem_free_kb"] = _safe_float(sysres.get("mds_mem_free_kb", 0))
        raw["mds_mem_buffers_kb"] = 0.0  # NX-OS does not report buffers
        raw["mds_mem_cache_kb"] = 0.0    # NX-OS does not report cache
        raw["mds_proc_mem_headroom_min"] = _safe_float(
            proc_mem.get("mds_proc_mem_headroom_min") or
            sysres.get("mds_proc_mem_headroom_min", 0) or 0
        )
        raw["mds_top_proc_cpu_1sec_pct"] = _safe_float(proc_cpu.get("mds_top_proc_cpu_1sec_pct", 0))
        raw["mds_top_proc_mem_used"] = _safe_float(proc_mem.get("mds_top_proc_mem_used", 0))
        raw["mds_proc_faults_24h"] = _safe_float(
            proc_log.get("mds_proc_faults_24h", 0)
        )

        # ---- Derived features ----
        cpu = raw["mds_cpu_total_used_pct"]
        self._cpu_history.append(cpu)
        self._mem_free_history.append(raw["mds_mem_free_kb"])

        # cpu_delta_1poll
        if self._prev_cpu is not None:
            raw["cpu_delta_1poll"] = cpu - self._prev_cpu
        else:
            raw["cpu_delta_1poll"] = 0.0
        self._prev_cpu = cpu

        # cpu_kernel_delta_1poll
        kernel = raw["mds_cpu_kernel_pct"]
        if self._prev_kernel is not None:
            raw["cpu_kernel_delta_1poll"] = kernel - self._prev_kernel
        else:
            raw["cpu_kernel_delta_1poll"] = 0.0
        self._prev_kernel = kernel

        # cpu_slope_10m (linear slope over last 10 polls)
        cpu_vals = self._cpu_history.values()
        if len(cpu_vals) >= 3:
            raw["cpu_slope_10m"] = self._linear_slope(cpu_vals)
        else:
            raw["cpu_slope_10m"] = 0.0

        # mem_free_delta_30m_kb
        mem_vals = self._mem_free_history.values()
        if len(mem_vals) >= 2:
            raw["mem_free_delta_30m_kb"] = mem_vals[-1] - mem_vals[0]
            raw["mds_mem_free_slope_30m"] = self._linear_slope(mem_vals)
        else:
            raw["mem_free_delta_30m_kb"] = 0.0
            raw["mds_mem_free_slope_30m"] = 0.0

        # mds_cpu_sustained_high_10m_final
        if cpu >= self._sustained_threshold:
            self._sustained_count = min(self._sustained_count + 1, 10)
        else:
            self._sustained_count = max(0, self._sustained_count - 1)
        # Fraction of last 10 polls that were sustained-high
        total_polls = min(self._poll_count, 10)
        if total_polls > 0:
            raw["mds_cpu_sustained_high_10m_final"] = float(self._sustained_count) / float(total_polls)
        else:
            raw["mds_cpu_sustained_high_10m_final"] = 0.0
        # Workbook alias used in System resources sheet.
        raw["mds_cpu_sustained_high_10m"] = raw["mds_cpu_sustained_high_10m_final"]

        # ---- Z-score and ML score ----
        if _sysres_logic is None:
            return {
                "sysres_risk": 0.0,
                "sysres_health": 1.0,
                "raw_features": raw,
                "poll_count": self._poll_count,
                "model_available": False,
            }

        z_vals = _sysres_logic.z_score_features(raw)
        risk = _sysres_logic.score(z_vals)

        return {
            "sysres_risk": float(risk),
            "sysres_health": max(0.0, min(1.0, 1.0 - float(risk))),
            "raw_features": raw,
            "poll_count": self._poll_count,
            "model_available": True,
        }

    @staticmethod
    def _linear_slope(values):
        """Compute linear regression slope (units per sample). Pure Python."""
        n = len(values)
        if n < 2:
            return 0.0
        sum_x = 0.0
        sum_y = 0.0
        sum_xy = 0.0
        sum_x2 = 0.0
        for i in range(n):
            x = float(i)
            y = float(values[i])
            sum_x += x
            sum_y += y
            sum_xy += x * y
            sum_x2 += x * x
        denom = n * sum_x2 - sum_x * sum_x
        if abs(denom) < 1e-12:
            return 0.0
        return (n * sum_xy - sum_x * sum_y) / denom


# ========================== SFP HEALTH COLLECTOR ==========================

class SFPHealthCollector(object):
    """
    Collects SFP/transceiver DOM metrics via cli.cli(), computes margins and
    optional rate-of-change features, then scores each port with the pure-Python
    binary RF from sfp_transceiver_health_logic.py.

    Result: worst-case risk across all present SFPs (max aggregation).
    """

    # Default SFP alarm thresholds (SFF-8472 / Cisco MDS FC typical)
    _DEFAULT_THRESHOLDS = {
        "temp_high_alarm": 85.0,  "temp_high_warn": 75.0,
        "temp_low_warn":   -5.0,  "temp_low_alarm": -10.0,
        "volt_high_alarm": 3.6,   "volt_high_warn": 3.5,
        "volt_low_warn":   3.1,   "volt_low_alarm": 3.0,
        "curr_high_alarm": 90.0,  "curr_high_warn": 80.0,
        "curr_low_alarm":  1.0,   "curr_low_warn":  2.0,
        "tx_pwr_high_alarm": 3.0, "tx_pwr_high_warn": 1.0,
        "tx_pwr_low_warn": -7.0,  "tx_pwr_low_alarm": -9.0,
        "rx_pwr_high_alarm": 0.0,  "rx_pwr_high_warn": -2.0,
        "rx_pwr_low_warn": -14.0,  "rx_pwr_low_alarm": -16.0,
    }

    def __init__(self, poll_interval_sec=300):
        self._poll_interval = poll_interval_sec
        self._poll_count = 0
        self._prev_snapshot = {}   # {port: sfp_dict} from last poll
        self._prev_time = 0.0
        self._last_port_risks = {}  # {port: {"sfp_risk": float, "rx_margin": float|None}}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_float(s, default=None):
        """Convert string to float, returning default on failure."""
        if s is None:
            return default
        try:
            return float(s)
        except (ValueError, TypeError):
            return default

    def _parse_transceiver_output(self, output):
        """
        Minimal parser for 'show interface transceiver details'.
        Returns list of dicts, one per present SFP.
        """
        import re
        sfps = []
        port_pat = re.compile(r'(fc\d+/\d+)\s+sfp\s+(is present|not present)',
                              re.IGNORECASE)
        markers = list(port_pat.finditer(output))
        for i, m in enumerate(markers):
            port = m.group(1).lower()
            present = "is present" in m.group(2).lower()
            if not present:
                continue
            start = m.start()
            end = markers[i + 1].start() if i + 1 < len(markers) else len(output)
            sec = output[start:end]
            sfp = {"port": port}

            # --- DOM measurement + threshold rows ---
            # Format: <Param>  <value> <unit> [alarm]  H_ALARM <unit> L_ALARM <unit> H_WARN <unit> L_WARN
            # us = optional unit suffix after each threshold value
            _us = r'(?:\s*(?:C|V|mA|dBm))?'
            def _parse_row(label, unit_pat):
                pat = re.compile(
                    label + r'\s+([\d.-]+|NA)\s*' + unit_pat +
                    r'\s*(?:\+\+|\+|--|-)?' +
                    r'\s+([\d.-]+|NA)' + _us +
                    r'\s+([\d.-]+|NA)' + _us +
                    r'\s+([\d.-]+|NA)' + _us +
                    r'\s+([\d.-]+|NA)',
                    re.IGNORECASE
                )
                hit = pat.search(sec)
                if hit:
                    return [self._safe_float(g) for g in hit.groups()]
                return None

            row = _parse_row(r'Temperature', r'C?')
            if row and row[0] is not None:
                sfp["temperature"]    = row[0]
                sfp["temp_high_alarm"] = row[1]
                sfp["temp_low_alarm"]  = row[2]
                sfp["temp_high_warn"]  = row[3]
                sfp["temp_low_warn"]   = row[4]

            row = _parse_row(r'Voltage', r'V?')
            if row and row[0] is not None:
                sfp["voltage"]         = row[0]
                sfp["volt_high_alarm"] = row[1]
                sfp["volt_low_alarm"]  = row[2]

            row = _parse_row(r'Current', r'mA?')
            if row and row[0] is not None:
                sfp["current"]         = row[0]
                sfp["curr_high_alarm"] = row[1]
                sfp["curr_low_alarm"]  = row[2]

            row = _parse_row(r'Tx\s+Power', r'dBm?')
            if row and row[0] is not None:
                sfp["tx_power"]          = row[0]
                sfp["tx_pwr_high_alarm"] = row[1]
                sfp["tx_pwr_low_alarm"]  = row[2]

            row = _parse_row(r'Rx\s+Power', r'dBm?')
            if row and row[0] is not None:
                sfp["rx_power"]          = row[0]
                sfp["rx_pwr_low_alarm"]  = row[2]  # low alarm is most critical

            # Transmit Fault Count
            m2 = re.search(r'Transmit Fault Count\s*[=:]?\s*(\d+)', sec, re.IGNORECASE)
            if m2:
                sfp["tx_fault_count"] = int(m2.group(1))

            # Fill missing thresholds from defaults
            for k, v in self._DEFAULT_THRESHOLDS.items():
                if sfp.get(k) is None:
                    sfp[k] = v

            # Must have at least temperature or rx_power to be useful
            if sfp.get("temperature") is not None or sfp.get("rx_power") is not None:
                sfps.append(sfp)

        return sfps

    def collect_and_score(self):
        """
        Run 'show interface transceiver details', parse, score each SFP.
        Maintains previous snapshot for rate-of-change features.

        Returns:
            dict:
                sfp_risk:         float 0-1, worst-case risk across all SFPs
                sfp_health:       float 0-1 (1 - sfp_risk)
                n_scored:         int, number of SFPs scored
                n_failing:        int, number of SFPs with risk > 0.5
                failing_ports:    list of port names with high risk
                model_available:  bool
                poll_count:       int
        """
        self._poll_count += 1
        result = {
            "sfp_risk": 0.0,
            "sfp_health": 1.0,
            "n_scored": 0,
            "n_failing": 0,
            "failing_ports": [],
            "model_available": _sfp_logic is not None,
            "poll_count": self._poll_count,
        }

        if _sfp_logic is None:
            return result

        # --- Collect transceiver data ---
        try:
            raw_output = _cli("show interface transceiver details")
        except Exception as e:
            result["error"] = str(e)
            return result

        sfps = self._parse_transceiver_output(raw_output)
        if not sfps:
            return result

        # --- Compute time delta for rate-of-change ---
        now = time.time()
        dt_hours = 0.0
        if self._prev_time > 0 and now > self._prev_time:
            dt_hours = (now - self._prev_time) / 3600.0

        # --- Score each SFP ---
        max_risk = 0.0
        n_scored = 0
        failing_ports = []
        port_risks = {}   # per-port: {port: {"sfp_risk": float, "rx_margin": float|None}}

        current_snapshot = {}
        for sfp in sfps:
            port = sfp.get("port", "")
            current_snapshot[port] = sfp
            prev = self._prev_snapshot.get(port)
            try:
                risk = _sfp_logic.score_risk(
                    sfp,
                    prev=prev,
                    dt_hours=dt_hours if prev is not None else 0.0,
                )
            except Exception:
                risk = None
            if risk is None:
                continue
            n_scored += 1
            if risk > max_risk:
                max_risk = risk
            if risk > 0.5:
                failing_ports.append(port)
            # Store per-port: compute Rx margin as percentage of alarm window
            # Normalized margin is comparable across different transceiver types
            rx_power = sfp.get("rx_power")
            rx_low_alarm = sfp.get("rx_pwr_low_alarm")
            rx_high_alarm = sfp.get("rx_pwr_high_alarm")
            
            margin = None
            if rx_power is not None and rx_low_alarm is not None and rx_high_alarm is not None:
                try:
                    rx = float(rx_power)
                    low = float(rx_low_alarm)
                    high = float(rx_high_alarm)
                    
                    # Calculate alarm window (operating range)
                    alarm_window = high - low
                    if alarm_window > 0:
                        # Distance to low and high alarms
                        dist_to_low = rx - low      # positive = above low alarm
                        dist_to_high = high - rx    # positive = below high alarm
                        
                        # Margin = minimum distance to either alarm boundary
                        abs_margin = min(dist_to_low, dist_to_high)
                        
                        # Normalize as percentage of alarm window
                        # 100% = center of range, 0% = at alarm, negative = violated
                        margin = (abs_margin / alarm_window) * 100.0
                except (ValueError, TypeError, ZeroDivisionError):
                    margin = None
            
            port_risks[port] = {"sfp_risk": risk, "rx_margin": margin}

        # --- Update snapshot ---
        self._prev_snapshot = current_snapshot
        self._prev_time = now

        result["sfp_risk"]      = max_risk
        result["sfp_health"]    = 1.0 - max_risk
        result["n_scored"]      = n_scored
        result["n_failing"]     = len(failing_ports)
        result["failing_ports"] = failing_ports
        result["port_risks"]    = port_risks   # {port: {"sfp_risk": float, "rx_margin": float|None}}
        self._last_port_risks   = port_risks   # cached for get_port_sfp_risks()
        return result

    def get_port_sfp_risks(self):
        """
        Return per-port SFP risk and Rx power margin from the last poll.
        Returns dict: {port_name: {"sfp_risk": float, "rx_margin": float or None}}
        """
        return dict(self._last_port_risks)


# ========================== COMPOSITE HEALTH SCORE ==========================

class SwitchHealthScorer(object):
    """
    Combines all component risk scores into a single switch health score.

    health = 1 - clamp( sum(weight_i * risk_i), 0, 1 )

    Components:
      - protocol_health   (from ProtocolHealthCollector)
      - system_resources   (from SystemResourcesCollector)
      - slow_drain_*       (from on_switch_inference.score_port, per-port)
      - oversubscription_* (from on_switch_inference.score_port, per-port)
      - sfp_transceiver    (from SFPHealthCollector via sfp_transceiver_health_logic)
    """

    def __init__(self):
        self._weights = dict(COMPONENT_WEIGHTS)

    def compute(self, component_risks):
        """
        Args:
            component_risks: dict mapping component name to risk score (0-1).
                Example:
                {
                    "protocol_health": 0.12,
                    "system_resources": 0.05,
                    "slow_drain_within_60s": 0.03,
                    "oversubscription_within_60s": 0.15,
                    "sfp_transceiver_health": 0.0,
                }

        Returns:
            dict with:
                switch_health: float 0-1
                weighted_risk: float 0-1
                alert_level: str
                component_contributions: dict
                available_components: list
                missing_components: list
        """
        # Determine which components have scores
        available = {}
        missing = []
        for comp, weight in self._weights.items():
            if comp in component_risks and component_risks[comp] is not None:
                available[comp] = {
                    "weight": weight,
                    "risk": float(component_risks[comp]),
                }
            else:
                missing.append(comp)

        if not available:
            return {
                "switch_health": 1.0,
                "weighted_risk": 0.0,
                "alert_level": "healthy",
                "component_contributions": {},
                "available_components": [],
                "missing_components": list(self._weights.keys()),
            }

        # Rebalance weights for available components only
        total_available_weight = sum(v["weight"] for v in available.values())
        if total_available_weight < 1e-9:
            total_available_weight = 1.0

        weighted_risk = 0.0
        contributions = {}
        for comp, info in available.items():
            rebalanced_weight = info["weight"] / total_available_weight
            contribution = rebalanced_weight * info["risk"]
            weighted_risk += contribution
            contributions[comp] = {
                "risk": info["risk"],
                "original_weight": info["weight"],
                "rebalanced_weight": round(rebalanced_weight, 6),
                "contribution": round(contribution, 6),
            }

        weighted_risk = max(0.0, min(1.0, weighted_risk))
        health = 1.0 - weighted_risk

        # Alert level
        if health >= ALERT_THRESHOLDS["healthy"]:
            alert = "healthy"
        elif health >= ALERT_THRESHOLDS["warning"]:
            alert = "warning"
        elif health >= ALERT_THRESHOLDS["degraded"]:
            alert = "degraded"
        else:
            alert = "critical"

        return {
            "switch_health": round(health, 6),
            "weighted_risk": round(weighted_risk, 6),
            "alert_level": alert,
            "component_contributions": contributions,
            "available_components": sorted(available.keys()),
            "missing_components": sorted(missing),
        }


# ========================== MAIN SCORER FACADE ==========================

class OnSwitchHealthManager(object):
    """
    Top-level manager that orchestrates all health scoring on-switch.

    Usage from mds_ai_custom.py:
        health_mgr = OnSwitchHealthManager()

        # In the main polling loop:
        # 1) Protocol health (every ~120s)
        if cycle_count % protocol_cadence == 0:
            protocol_result = health_mgr.score_protocol_health()

        # 2) System resources (every ~60s)
        sysres_result = health_mgr.score_system_resources()

        # 3) After per-port fabric scoring:
        port_risks = {...}  # from on_switch_inference.score_port()
        composite = health_mgr.compute_switch_health(
            port_risks=port_risks,
        )
    """

    def __init__(self, protocol_poll_sec=120, sysres_poll_sec=60, sfp_poll_sec=300):
        self._protocol = ProtocolHealthCollector(poll_interval_sec=protocol_poll_sec)
        self._sysres = SystemResourcesCollector(poll_interval_sec=sysres_poll_sec)
        self._sfp = SFPHealthCollector(poll_interval_sec=sfp_poll_sec)
        self._composite = SwitchHealthScorer()
        self._last_protocol = None
        self._last_sysres = None
        self._last_sfp = None
        self._last_protocol_ts = 0.0
        self._last_sysres_ts = 0.0
        self._last_sfp_ts = 0.0
        self._protocol_poll_sec = protocol_poll_sec
        self._sysres_poll_sec = sysres_poll_sec
        self._sfp_poll_sec = sfp_poll_sec

    def score_protocol_health(self):
        """Collect and score protocol health. Injects sysres + sfp features if available."""
        ext = {}
        # Cross-inject system resource features (zero CLI cost)
        if self._last_sysres and self._last_sysres.get("raw_features"):
            sysres_raw = self._last_sysres["raw_features"]
            for key in (
                "mds_cpu_user_pct", "mds_cpu_kernel_pct", "mds_cpu_idle_pct",
                "mds_cpu_total_used_pct", "mds_load_avg_1m", "mds_load_avg_5m",
                "mds_load_avg_15m", "mds_processes_total", "mds_processes_running",
                "mds_mem_total_kb", "mds_mem_used_kb", "mds_mem_free_kb",
                "mds_mem_used_pct", "mds_mem_buffers_kb", "mds_mem_cache_kb",
                "mds_mem_free_slope_30m", "mds_cpu_sustained_high_10m",
            ):
                if key in sysres_raw:
                    ext[key] = sysres_raw[key]
        # Cross-inject SFP aggregate features (zero CLI cost)
        if self._last_sfp:
            sfp_result = self._last_sfp
            ext["sfp_present"] = sfp_result.get("n_scored", 0)
            # Aggregate SFP metrics from port_risks if available
            port_risks = sfp_result.get("port_risks", {})
            if port_risks:
                margins = [pr.get("rx_margin", 0) for pr in port_risks.values()
                           if pr.get("rx_margin") is not None]
                if margins:
                    ext["sfp_rx_power_margin_dBm"] = min(margins)
                ext["sfp_tx_fault_count"] = sum(
                    1 for pr in port_risks.values() if pr.get("sfp_risk", 0) > 0.7
                )
            # Aggregate DOM values from the SFP collector's snapshot
            sfp_coll = self._sfp
            if hasattr(sfp_coll, '_prev_snapshot') and sfp_coll._prev_snapshot:
                snap = sfp_coll._prev_snapshot
                rx_powers = [s.get("rx_power") for s in snap.values() if s.get("rx_power") is not None]
                tx_powers = [s.get("tx_power") for s in snap.values() if s.get("tx_power") is not None]
                temps = [s.get("temperature") for s in snap.values() if s.get("temperature") is not None]
                volts = [s.get("voltage") for s in snap.values() if s.get("voltage") is not None]
                currs = [s.get("current") for s in snap.values() if s.get("current") is not None]
                rx_alarms = [s.get("rx_pwr_low_alarm") for s in snap.values() if s.get("rx_pwr_low_alarm") is not None]
                rx_warns = [s.get("rx_pwr_low_warn", s.get("rx_pwr_low_alarm")) for s in snap.values()
                            if s.get("rx_pwr_low_alarm") is not None]
                if rx_powers:
                    ext["sfp_rx_power_dBm"] = min(float(v) for v in rx_powers)
                if tx_powers:
                    ext["sfp_tx_power_dBm"] = min(float(v) for v in tx_powers)
                if temps:
                    ext["sfp_temperature_C"] = max(float(v) for v in temps)
                if volts:
                    ext["sfp_voltage_V"] = min(float(v) for v in volts)
                if currs:
                    ext["sfp_current_mA"] = max(float(v) for v in currs)
                if rx_alarms:
                    ext["sfp_rx_alarm_low_dBm"] = max(float(v) for v in rx_alarms)
                if rx_warns:
                    ext["sfp_rx_warn_low_dBm"] = max(float(v) for v in rx_warns)
        self._last_protocol = self._protocol.collect_and_score(
            external_features=ext if ext else None
        )
        self._last_protocol_ts = time.time()
        return self._last_protocol

    def score_system_resources(self):
        """Collect and score system resources. Returns result dict."""
        self._last_sysres = self._sysres.collect_and_score()
        self._last_sysres_ts = time.time()
        return self._last_sysres

    def score_sfp_health(self):
        """Collect and score SFP transceiver health. Returns result dict."""
        self._last_sfp = self._sfp.collect_and_score()
        self._last_sfp_ts = time.time()
        return self._last_sfp

    def get_sfp_port_risks(self):
        """
        Return per-port SFP risk and Rx power margin from the last SFP poll.
        Returns dict: {port_name: {"sfp_risk": float, "rx_margin": float or None}}
        Empty dict if SFP data has not been collected yet.
        """
        return self._sfp.get_port_sfp_risks()

    def compute_switch_health(self, port_risks=None):
        """
        Compute composite switch health score.

        Args:
            port_risks: dict from on_switch_inference per-port scoring, e.g.:
                {
                    "slow_drain_within_60s": 0.03,
                    "oversubscription_within_60s": 0.15,
                    "sfp_transceiver_health": 0.0,
                }

        Returns:
            Composite health result dict from SwitchHealthScorer.compute()
        """
        component_risks = {}
        now = time.time()
        # Staleness threshold: exclude component if older than 3x its poll interval
        _STALE_FACTOR = 3.0

        # Protocol health (skip if warmup or stale)
        if (self._last_protocol
                and self._last_protocol.get("model_available")
                and not self._last_protocol.get("warmup")
                and (now - self._last_protocol_ts) < _STALE_FACTOR * self._protocol_poll_sec):
            component_risks["protocol_health"] = self._last_protocol.get("protocol_risk", 0.0)

        # System resources (skip if stale)
        if (self._last_sysres
                and self._last_sysres.get("model_available")
                and (now - self._last_sysres_ts) < _STALE_FACTOR * self._sysres_poll_sec):
            component_risks["system_resources"] = self._last_sysres.get("sysres_risk", 0.0)

        # SFP transceiver health (skip if stale)
        if (self._last_sfp
                and self._last_sfp.get("model_available")
                and self._last_sfp.get("n_scored", 0) > 0
                and (now - self._last_sfp_ts) < _STALE_FACTOR * self._sfp_poll_sec):
            component_risks["sfp_transceiver_health"] = self._last_sfp.get("sfp_risk", 0.0)

        # Per-port / fabric components (from on_switch_inference)
        if port_risks:
            for key in ("slow_drain_within_60s", "oversubscription_within_60s"):
                if key in port_risks:
                    component_risks[key] = float(port_risks[key])

        return self._composite.compute(component_risks)

    def get_status(self):
        """Return current health state summary."""
        status = {
            "protocol_logic_loaded": _protocol_logic is not None,
            "sysres_logic_loaded": _sysres_logic is not None,
            "sfp_logic_loaded": _sfp_logic is not None,
            "protocol_polls": self._protocol._poll_count,
            "sysres_polls": self._sysres._poll_count,
            "sfp_polls": self._sfp._poll_count,
        }
        if self._last_protocol:
            status["last_protocol_health"] = self._last_protocol.get("protocol_health")
        if self._last_sysres:
            status["last_sysres_health"] = self._last_sysres.get("sysres_health")
        if self._last_sfp:
            status["last_sfp_health"] = self._last_sfp.get("sfp_health")
            status["sfp_n_scored"] = self._last_sfp.get("n_scored", 0)
            status["sfp_failing_ports"] = self._last_sfp.get("failing_ports", [])
        return status


# ========================== SELF-TEST ==========================

if __name__ == "__main__":
    print("=== on_switch_health_scorer self-test ===")
    print("")

    # Test 1: Pure-Python LR scorers loaded?
    print("protocol_health_logic loaded: %s" % (_protocol_logic is not None))
    print("system_resources_logic loaded: %s" % (_sysres_logic is not None))

    if _protocol_logic:
        # Score with all-zero z-features (reference point only; not guaranteed "healthy")
        z_zeros = [0.0] * len(_protocol_logic.FEATURES)
        risk_ref = _protocol_logic.score(z_zeros)
        print("Protocol health (z=0 reference): risk=%.4f, health=%.4f" % (risk_ref, 1.0 - risk_ref))

        # Score with elevated risk features
        z_risk = [0.0] * len(_protocol_logic.FEATURES)
        # Set fcns_reject_responses_sent_delta_z to +3 (high risk)
        z_risk[19] = 3.0  # fcns_reject_responses_sent_delta_z
        z_risk[51] = 3.0  # fcns_reject_rate_5m_z
        risk_bad = _protocol_logic.score(z_risk)
        print("Protocol health (high FCNS rejects): risk=%.4f, health=%.4f" % (risk_bad, 1.0 - risk_bad))

    if _sysres_logic:
        z_zeros = [0.0] * len(_sysres_logic.FEATURES)
        risk_healthy = _sysres_logic.score(z_zeros)
        print("System resources (z=0 baseline): risk=%.4f, health=%.4f" % (risk_healthy, 1.0 - risk_healthy))

        # High CPU spike
        z_risk = [0.0] * len(_sysres_logic.FEATURES)
        z_risk[0] = 3.0  # mds_cpu_total_used_pct_z
        z_risk[7] = 3.0  # cpu_delta_1poll_z
        risk_bad = _sysres_logic.score(z_risk)
        print("System resources (CPU spike): risk=%.4f, health=%.4f" % (risk_bad, 1.0 - risk_bad))

    # Test 2: Composite scorer
    print("")
    scorer = SwitchHealthScorer()
    result = scorer.compute({
        "protocol_health": 0.05,
        "system_resources": 0.02,
        "slow_drain_within_60s": 0.01,
        "oversubscription_within_60s": 0.03,
    })
    print("Composite (healthy): health=%.4f, alert=%s" % (result["switch_health"], result["alert_level"]))
    print("  contributions: %s" % result["component_contributions"])

    result2 = scorer.compute({
        "protocol_health": 0.95,
        "system_resources": 0.80,
        "slow_drain_within_60s": 0.50,
    })
    print("Composite (degraded): health=%.4f, alert=%s" % (result2["switch_health"], result2["alert_level"]))

    print("")
    print("=== self-test complete ===")
