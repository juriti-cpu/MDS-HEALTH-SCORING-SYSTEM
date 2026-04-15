#!/usr/bin/env python3
"""
prepare_protocol_training.py
─────────────────────────────
Reads the long-format protocol CSVs from the live sampler, cleans /
flattens / pivots them into a single wide-format training CSV, engineers
features, injects synthetic unhealthy data, labels, and outputs a
training-ready file for ML-based protocol health scoring.

Input files (from mds_protocol_sampler.py):
    protocol_metrics.csv   — dynamic counters  (ts, host, vsan, metric, value)
    protocol_config.csv    — static config flags (same schema, different cadence)

Output:
    protocol_training.csv  — wide-format, one row per (ts, host)
        columns: ts, host, <gauge_features>, <delta_features>,
                 <rolling_features>, <config_features>,
                 <sub_labels>, target, source

Pipeline:
    1. Read long CSVs
    2. VSAN aggregation → host-level  (sum counters, min flags)
    3. Pivot to wide format:  (ts, host) → columns
    4. Forward-fill config metrics to align with dynamic timestamps
    5. Compute deltas for counter-type metrics
    6. Compute rolling / derived features  (5-min windows)
    7. Inject synthetic unhealthy rows  (~15% of total)
    8. Label all rows  (target = 0 healthy, 1 unhealthy)
    9. Write CSV  +  print feature summary

Usage:
    python3 prepare_protocol_training.py \\
        --in-dir /ws/juriti-bgl/proto_live \\
        --out    /ws/juriti-bgl/proto_live/protocol_training.csv

    # Custom synthetic fraction:
    python3 prepare_protocol_training.py \\
        --in-dir /ws/juriti-bgl/proto_live \\
        --synth-frac 0.20
"""
from __future__ import print_function

import argparse
import csv
import math
import os
import random
import sys
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timedelta

# ─────────────────────────────────────────────────────────────────────────────
#  Metric classification
# ─────────────────────────────────────────────────────────────────────────────

# Metrics taken ONLY from vsan=0 (global).  If they appear at vsan>=1,
# the per-VSAN rows are duplicate artefacts and are ignored.
_GLOBAL_METRICS = {
    "flogi_total", "flogi_distinct_port_names", "flogi_distinct_node_names",
    "flogi_interfaces_with_logins", "flogi_max_per_interface",
    "sma_total_events", "sma_alarm_events", "sma_warning_events",
    "sma_falling_events", "sma_distinct_counters", "sma_distinct_entities",
    "sma_policy_with_events",
    # System resources — always global (no vsan dimension)
    "mds_load_avg_1m", "mds_load_avg_5m", "mds_load_avg_15m",
    "mds_processes_total", "mds_processes_running",
    "mds_cpu_user_pct", "mds_cpu_kernel_pct", "mds_cpu_idle_pct",
    "mds_cpu_total_used_pct", "mds_cpu_sustained_high_10m",
    "mds_mem_total_kb", "mds_mem_used_kb", "mds_mem_free_kb",
    "mds_mem_buffers_kb", "mds_mem_cache_kb",
    "mds_mem_used_pct", "mds_mem_free_slope_30m",
    "cpu_history_1m_avg_pct", "cpu_history_5m_avg_pct",
    "cpu_history_15m_avg_pct", "cpu_history_peak_60s_pct",
    "sysres_mem_buffers_kb", "sysres_mem_cache_kb",
}

# Metrics aggregated by MIN across vsan>=1  (worst-case flag)
_AGG_MIN = {
    "fspf_operational_up",
    "fcdomain_state_stable",       # 0 if ANY VSAN's fcdomain is unstable
    "zone_active_db_available",    # 0 if ANY VSAN's zone DB is unavailable
    "zone_merge_status_ok",        # 0 if ANY VSAN has merge failure
    "zone_distribution_ok",        # 0 if ANY VSAN has distribution error
}

# Metrics aggregated by MAX across vsan>=1
_AGG_MAX = {
    "fspf_lsr_maxage",
    "fcdomain_is_principal",       # 1 if principal in any VSAN
    "fcdomain_distribution_enabled",
    "zone_default_permit",         # 1 if any VSAN default-permits
    "zone_mode_enhanced",
    "zone_hard_zoning_enabled",
    "zone_smart_zoning_enabled",
    "zone_distribute_full",
    "sma_policy_active",
    # Environment — global (vsan=0), but in case of per-module data:
    "env_inlet_temp_max",
    "env_outlet_temp_max",
    "env_asic_temp_max",
    "env_cpu_temp",
    "env_fan_all_ok",
    "env_power_redundancy_ok",
}

# All other per-VSAN metrics → aggregate by SUM across vsan>=1

# ── Features that are GAUGES  (absolute value is the training feature) ───
GAUGE_FEATURES = [
    "flogi_total",
    "flogi_distinct_port_names",
    "flogi_distinct_node_names",
    "flogi_interfaces_with_logins",       # how many ports have FLOGI sessions
    "flogi_max_per_interface",             # max FLOGI sessions on any single port
    "fcns_total_entries",
    "rscn_scr_entries",
    "fspf_operational_up",
    "fspf_lsr_count",
    "fspf_lsr_maxage",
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
    # ── System resources  (System resources sheet R4-R16) ─────────────────
    "mds_load_avg_1m",                     # 1-min load average
    "mds_load_avg_5m",                     # 5-min load average
    "mds_load_avg_15m",                    # 15-min load average
    "mds_processes_total",                 # total processes
    "mds_processes_running",               # running processes
    "mds_cpu_user_pct",                    # CPU user %
    "mds_cpu_kernel_pct",                  # CPU kernel %
    "mds_cpu_idle_pct",                    # CPU idle %
    "mds_cpu_total_used_pct",              # 100 - idle  (derived)
    "mds_cpu_sustained_high_10m",          # minutes >80% in last 10m
    "mds_mem_total_kb",                    # total RAM
    "mds_mem_used_kb",                     # used RAM
    "mds_mem_free_kb",                     # free RAM
    "mds_mem_buffers_kb",                  # buffer memory
    "mds_mem_cache_kb",                    # cache memory
    "mds_mem_used_pct",                    # used / total * 100
    "mds_mem_free_slope_30m",              # slope of free memory over 30m
    # ── CPU history  (Sheet1 R43) ─────────────────────────────────────────
    "cpu_history_1m_avg_pct",              # CPU avg last 1 min
    "cpu_history_5m_avg_pct",              # CPU avg last 5 min
    "cpu_history_15m_avg_pct",             # CPU avg last 15 min
    "cpu_history_peak_60s_pct",            # peak CPU in last 60s
    # ── FSPF topology / database  (Sheet1 R18-R26) ───────────────────────
    "fspf_spf_delay_ms",                   # SPF throttle/delay
    "fspf_db_domain_count",                # domains in FSPF database
    "fspf_db_total_links",                 # total ISL links known
    "fspf_db_path_diversity",              # min equal-cost path ratio
    "fspf_db_distinct_neighbors",          # distinct FSPF neighbors
    "fspf_local_domain_id",                # local domain id
    # ── FSPF per-interface aggregates ─────────────────────────────────────
    "fspf_intf_count",                     # total FSPF interfaces
    "fspf_intf_full_count",                # interfaces in FULL state
    "fspf_intf_cost_min",                  # min interface cost
    "fspf_intf_cost_max",                  # max interface cost
    "fspf_intf_distinct_neighbor_count",   # distinct neighbor domains
    # ── Interface brief  (Sheet1 R55-R60) ────────────────────────────────
    "intf_brief_total_ports",
    "intf_brief_up_ports",
    "intf_brief_used_port_count",
    "intf_brief_port_utilization_pct",
    "intf_brief_error_state_count",
    "intf_brief_mode_F",
    "intf_brief_mode_E",
    "intf_brief_mode_TE",
    "intf_brief_mode_NP",
    "intf_brief_mode_other",               # modes outside F/E/TE/NP
    "intf_brief_status_up",
    "intf_brief_status_trunking",
    "intf_brief_status_down",
    "intf_brief_status_sfpAbsent",
    "intf_brief_status_init",
    "intf_brief_status_notConnected",      # not-connected ports
    "intf_brief_status_other",             # other statuses
    # ── FC2 port state  (Sheet1 R69-R73) ─────────────────────────────────
    "fc2_port_total",
    "fc2_port_up",
    "fc2_port_down",
    "fc2_flogi_entry_count",
    "fc2_flogi_distinct_vsans",
    "fc2_vsan_active",
    "fc2_drop_port_count",                 # ports with non-zero FC2 drops
    # ── Per-port BB-credit  (Sheet1 R64) ─────────────────────────────────
    "intf_bb_tx_credit",
    "intf_bb_rx_credit",
    "intf_bb_rx_remaining",
    "intf_bb_tx_remaining",
    "intf_bb_is_up",
    "intf_bb_perf_buffers",                # performance buffers
    "intf_bb_tx_lp_remaining",             # low-priority tx remaining
    # ── SFP transceiver diagnostics  (Sheet1 R66) ────────────────────────
    "sfp_present",
    "sfp_rx_power_dBm",
    "sfp_tx_power_dBm",
    "sfp_temperature_C",
    "sfp_voltage_V",
    "sfp_current_mA",
    "sfp_rx_power_margin_dBm",
    "sfp_tx_fault_count",
    "sfp_rx_alarm_low_dBm",                # Rx low-alarm threshold
    "sfp_rx_warn_low_dBm",                 # Rx low-warning threshold
    # ── Environment temperature  (show environment temperature) ──────────
    "env_sensor_count",
    "env_sensor_ok_count",
    "env_inlet_temp_max",
    "env_outlet_temp_max",
    "env_asic_temp_max",
    "env_cpu_temp",
    "env_temp_minor_margin_min",
    # ── Syslog events  (Sheet1 R74, R77-R78) ─────────────────────────────
    "log_total_lines",
    "log_severity_0_emergency",
    "log_severity_1_alert",
    "log_severity_2_critical",
    "log_severity_3_error",
    "log_severity_4_warning",
    "log_severity_5_notice",               # notice-level syslog events
    "log_severity_6_info",                 # info-level syslog events
    "log_severity_7_debug",                # debug-level syslog events
    "log_fc2_events",
    "log_zone_events",
    "log_link_events",
    "log_fspf_events",
    "log_vsan_events",
    "log_config_events",
    "log_distinct_facilities",
    # ── Per-port interface rates  (computed by sampler) ───────────────────
    "intf_ctr_input_rate_bps",             # input throughput rate
    "intf_ctr_output_rate_bps",            # output throughput rate
]

# ── Features that are COUNTERS  (always-increasing; delta = training feature)
COUNTER_METRICS = [
    # FCNS
    "fcns_registration_requests_received",
    "fcns_rscns_received",
    "fcns_queries_received",
    "fcns_rscns_sent",
    "fcns_queries_sent",
    "fcns_reject_responses_sent",
    # RSCN  (the 22 counters)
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
    "rscn_scr_received",
    "rscn_scr_acc_sent",
    "rscn_scr_rjt_sent",
    "rscn_cswr_sent",
    "rscn_cswr_received",
    "rscn_cswr_acc_sent",
    "rscn_cswr_acc_received",
    "rscn_cswr_rjt_sent",
    "rscn_cswr_rjt_received",
    "rscn_cswr_rjt_not_sent",
    # FSPF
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
    # FSPF statistics (advanced — Excel Sheet1 R19-R24)
    # NOTE: The sampler aggregates per-interface FSPF stats into host-level
    # metrics.  These match the actual metric names in protocol_metrics.csv.
    "fspf_intf_dead_expiry_total",    # sum of dead-interval expirations across all FSPF intfs
    "fspf_intf_rx_error_total",       # sum of rx errors across FSPF interfaces
    "fspf_intf_rx_hello_total",       # sum of rx hello across FSPF interfaces
    "fspf_intf_tx_hello_total",       # sum of tx hello across FSPF interfaces
    # ── Per-port interface counters: additional (Sheet1 R61-R65) ──────────
    "intf_ctr_too_long",              # oversized frames
    "intf_ctr_too_short",             # undersized frames
    # FCDOMAIN
    "fcdomain_disruptive_reconfigs",
    "fcdomain_non_disruptive_reconfigs",
    "fcdomain_principal_switch_selections",
    "fcdomain_local_was_principal",
    # Zone
    "zone_rscn_sent",
    "zone_change_requests_recvd",
    "zone_change_requests_sent",
    "zone_change_rejects_recvd",
    "zone_change_rejects_sent",
    "zone_merge_requests_recvd",
    "zone_merge_requests_sent",
    "zone_merge_accepts_recvd",
    "zone_merge_accepts_sent",
    "zone_merge_rejects_recvd",
    "zone_merge_rejects_sent",
    # ── Per-port interface counters  (Sheet1 R61-R65) ─────────────────────
    "intf_ctr_input_frames",
    "intf_ctr_output_frames",
    "intf_ctr_input_bytes",
    "intf_ctr_output_bytes",
    "intf_ctr_input_discards",
    "intf_ctr_input_errors",
    "intf_ctr_crc_fcs",
    "intf_ctr_unknown_class",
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
    # ── FC2 packet counters  (Sheet1 R69-R72) ────────────────────────────
    "fc2_total_txpkts",
    "fc2_total_rxpkts",
    "fc2_total_txdrop",
    "fc2_total_rxdrop",
    "fc2_total_txerr",
    "fc2_very_bad_frames_rx",
    "fc2_drop_total_txdrop",
    "fc2_drop_total_rxdrop",
    "fc2_drop_total_txerr",
    # ── Accounting log events  (Sheet1 R77) ───────────────────────────────
    "acct_total_entries",
    "acct_config_changes",
]

# ── Config features (from protocol_config.csv, forward-filled) ──────────
CONFIG_FEATURES = [
    "fcdomain_distribution_enabled",
    "fcdomain_state_stable",
    "fcdomain_is_principal",
    "zone_default_permit",
    "zone_active_db_available",
    "zone_mode_enhanced",
    "zone_hard_zoning_enabled",
    "zone_smart_zoning_enabled",
    "zone_distribute_full",
    "zone_full_db_bytes",
    "zone_active_db_bytes",
    "zone_full_db_zones",
    "zone_active_db_zones",
    "zone_full_db_zonesets",
    "sma_policy_active",
    # Excel Sheet1 R7: zone merge status (1=ok, 0=failure/in-progress)
    "zone_merge_status_ok",
    # Excel Sheet1 R9: zone distribution status (1=committed, 0=error/pending)
    "zone_distribution_ok",
    # Excel Sheet1 R5: zone member count in active zoneset
    "zone_member_count",
    # Excel Sheet1 R4: zone count in active zoneset
    "zone_active_zone_count",
    # Drop fcdomain_current_domain_id — it's an identifier, not a health signal
    # ── FC2 VSAN state  (Sheet1 R75) ──────────────────────────────────────
    "fc2_vsan_total",
    # ── Accounting log audit  (Sheet1 R77) ────────────────────────────────
    "acct_distinct_users",
    "acct_distinct_sources",
    # ── Module/HA status  (Sheet1 R28-R30) ────────────────────────────────
    "module_total",                        # total modules/linecards
    "module_active",                       # active modules
    "module_standby",                      # standby modules
    "module_powered_dn",                   # powered-down modules
    "module_failed",                       # failed modules
    "module_diag_pass",                    # modules passing diagnostics
    "module_diag_fail",                    # modules failing diagnostics
    # ── System health tests  (Sheet1 R37) ──────────────────────────────────
    "sys_health_all_ok",                   # 1 if all system health tests pass
    "sys_health_running",                  # 1 if health monitor running
    "sys_health_test_count",               # total health tests
    # ── Uptime  (System resources sheet R25-R26) ──────────────────────────
    "system_uptime_seconds",               # switch uptime in seconds
    # ── Environment fan  (show environment fan) ────────────────────────────
    "env_fan_total",
    "env_fan_ok",
    "env_fan_absent",
    "env_fan_all_ok",
    # ── Environment power  (show environment power) ────────────────────────
    "env_psu_total",
    "env_psu_ok",
    "env_psu_absent",
    "env_power_capacity_w",
    "env_power_allocated_w",
    "env_power_available_w",
    "env_power_redundancy_ok",
]

DELTA_FEATURES = [m + "_delta" for m in COUNTER_METRICS]

# ── Rolling / derived features ───────────────────────────────────────────
ROLLING_FEATURES = [
    "fspf_spf_rate_5m",                # sum of fspf_spf_computations_delta over 5-min
    "fspf_error_rate_5m",              # sum of (rx_error + checksum + retransmit) deltas over 5-min
    "rscn_total_sent_rate_5m",         # sum of rscn_sw_rscn_sent_delta + rscn_rscn_sent_delta over 5-min
    "zone_reject_rate_5m",             # sum of zone merge/change reject deltas over 5-min
    "fcns_reject_rate_5m",             # sum of fcns_reject_responses_sent_delta over 5-min
    "flogi_change_3poll",              # flogi_total[now] - flogi_total[3 polls ago]
    "fspf_spf_sustained_3poll",        # 1 if spf_computations_delta > 0 in all last 3 polls
    "fcdomain_instability_5m",         # sum of disruptive_reconfigs_delta + principal_switch_selections_delta over 5m
    # ── New derived features from Excel Sheet1 ───────────────────────────
    "flogi_churn_rate_5m",             # Excel R13: |flogi_total change| over 5-min window
    "fcns_flogi_delta",                # Excel R14: |fcns_total_entries - flogi_total| (mismatch = stale NS)
    "fspf_adjacency_instability_5m",   # Excel R22: sum of nbr_state_transitions_delta over 5m
    "fspf_dead_interval_rate_5m",      # Excel R24: sum of dead_interval_expiry_delta over 5m
    "fspf_lsdb_change_rate_5m",        # Excel R19: sum of lsdb_change_count_delta over 5m
    "fcns_dereg_rate_5m",              # Excel Sheet2 R16: deregistration rate over 5m
    "rscn_reject_rate_5m",             # RSCN RJT rate (sent+received) over 5m
    "zone_merge_activity_5m",          # zone merge requests + accepts + rejects total over 5m
    # ── New derived features from interface/FC2/logging data ─────────────
    "intf_error_rate_5m",              # sum of (crc + input_errors + output_errors + zone_drops + timeout_discards + credit_loss) deltas
    "link_flap_rate_5m",              # sum of (link_failures + sync_losses + signal_losses) deltas
    "fc2_drop_rate_5m",               # sum of (fc2_total_txdrop + fc2_total_rxdrop + fc2_total_txerr) deltas
    "log_error_burst_5m",             # sum of log_severity_3_error over 5-min window
    "sfp_rx_degraded_3poll",          # 1 if sfp_rx_power_dBm dropped > 2dBm in last 3 polls
    # ── New: environment / power / module / system resource derived ───────
    "env_temp_delta",                  # outlet_temp_max - inlet_temp_max (airflow health)
    "power_margin_pct",                # (available - allocated) / available * 100
    "module_health_pct",               # (active + standby) / total * 100
    "fspf_adjacency_ratio",            # fspf_intf_full_count / fspf_intf_count (health ratio)
    "mem_pressure_pct",                # (used - buffers - cache) / total * 100 (real pressure)
    "cpu_load_trend_5m",               # mds_load_avg_5m - mds_load_avg_15m (rising load)
]

# ── Labels for unhealthy synthetic rows ──────────────────────────────────
SUB_LABELS = [
    "label_fspf_instability",
    "label_rscn_storm",
    "label_zone_failure",
    "label_flogi_loss",
    "label_fcns_errors",
    "label_sma_alarm",
    "label_fcdomain_instability",
    # ── New sub-labels from Excel Sheet1 analysis ────────────────────────
    "label_zone_merge_failure",         # Excel R7: merge failure event
    "label_fspf_adjacency_loss",        # Excel R22-R24: dead interval + neighbor loss
    "label_multi_protocol_cascade",     # Multi-protocol simultaneous failure
    # ── New sub-labels from interface/FC2/SFP/logging data ───────────────
    "label_link_errors",               # high CRC / link_failures / sync_losses / signal_losses
    "label_sfp_degraded",              # low rx_power / near alarm threshold / tx_fault
    "label_fc2_drops",                 # elevated FC2 TX/RX drop or error counters
    "label_port_flap",                 # ports cycling up/down (link_events in logs + status_init count)
    # ── Environment failure sub-labels ───────────────────────────────────
    "label_env_thermal",               # over-temp / sensor failure / fan degradation
    "label_env_power",                 # PSU failure / power redundancy lost
]

# ─────────────────────────────────────────────────────────────────────────────
#  Synthetic generation configuration
# ─────────────────────────────────────────────────────────────────────────────

# Binary flag features — skip Gaussian noise; value is 0/1 only.
_BINARY_FEATURES = frozenset([
    "fspf_operational_up", "fcdomain_state_stable", "fcdomain_is_principal",
    "fcdomain_distribution_enabled",
    "zone_default_permit", "zone_active_db_available", "zone_mode_enhanced",
    "zone_hard_zoning_enabled", "zone_smart_zoning_enabled", "zone_distribute_full",
    "sma_policy_active", "zone_merge_status_ok", "zone_distribution_ok",
    "env_fan_all_ok", "intf_bb_is_up", "sfp_present",
    "fspf_spf_sustained_3poll", "sfp_rx_degraded_3poll",
    "env_power_redundancy_ok",
    "sys_health_all_ok", "sys_health_running",
])

# Integer count features — round after noise so values remain discrete.
_INTEGER_COUNT_FEATURES = frozenset([
    "flogi_total", "flogi_distinct_port_names", "flogi_distinct_node_names",
    "flogi_interfaces_with_logins", "flogi_max_per_interface",
    "fcns_total_entries", "rscn_scr_entries", "fspf_lsr_count",
    "fcdomain_free_fcids", "fcdomain_assigned_fcids", "fcdomain_reserved_fcids",
    "sma_distinct_counters", "sma_distinct_entities",
    "mds_processes_total", "mds_processes_running",
    "intf_brief_total_ports", "intf_brief_up_ports", "intf_brief_used_port_count",
    "intf_brief_error_state_count", "intf_brief_mode_F", "intf_brief_mode_E",
    "intf_brief_mode_TE", "intf_brief_mode_NP", "intf_brief_mode_other",
    "intf_brief_status_up", "intf_brief_status_trunking", "intf_brief_status_down",
    "intf_brief_status_sfpAbsent", "intf_brief_status_init",
    "intf_brief_status_notConnected", "intf_brief_status_other",
    "fc2_port_total", "fc2_port_up", "fc2_port_down", "fc2_flogi_entry_count",
    "fc2_flogi_distinct_vsans", "fc2_vsan_active", "fc2_drop_port_count",
    "intf_bb_tx_credit", "intf_bb_rx_credit", "intf_bb_rx_remaining", "intf_bb_tx_remaining",
    "intf_bb_perf_buffers",
    "sfp_tx_fault_count", "env_sensor_count", "env_sensor_ok_count",
    "env_temp_minor_margin_min", "log_total_lines", "log_distinct_facilities",
    "env_fan_total", "env_fan_ok", "env_fan_absent",
    "env_psu_total", "env_psu_ok", "env_psu_absent",
    "module_total", "module_active", "module_standby",
    "module_powered_dn", "module_failed",
    "module_diag_pass", "module_diag_fail",
    "sys_health_test_count",
    "zone_member_count", "zone_active_zone_count", "zone_full_db_zones",
    "zone_active_db_zones", "zone_full_db_zonesets", "fc2_vsan_total",
    "acct_distinct_users", "acct_distinct_sources",
    "log_severity_0_emergency", "log_severity_1_alert", "log_severity_2_critical",
    "log_severity_3_error", "log_severity_4_warning",
    "log_severity_5_notice", "log_severity_6_info", "log_severity_7_debug",
    "log_fc2_events", "log_zone_events", "log_link_events", "log_fspf_events",
    "log_vsan_events", "log_config_events",
    "fspf_db_domain_count", "fspf_db_total_links", "fspf_db_distinct_neighbors",
    "fspf_intf_count", "fspf_intf_full_count", "fspf_intf_distinct_neighbor_count",
])

# Minimum noise std per feature when historical std is near zero.
# Ensures background features get realistic perturbation even on healthy data.
_FEATURE_MIN_STD = {
    "sfp_rx_power_dBm":               0.20,  # ±0.2 dBm measurement noise
    "sfp_tx_power_dBm":               0.20,
    "sfp_temperature_C":              1.00,
    "sfp_voltage_V":                  0.05,
    "sfp_current_mA":                 1.00,
    "env_inlet_temp_max":             0.50,
    "env_outlet_temp_max":            0.80,
    "env_asic_temp_max":              1.00,
    "env_cpu_temp":                   1.00,
    "intf_brief_port_utilization_pct": 0.50,
    "sfp_rx_power_margin_dBm":        0.20,
    "fspf_lsr_maxage":                0.50,
    # System resources
    "mds_cpu_user_pct":                1.00,
    "mds_cpu_kernel_pct":              0.50,
    "mds_cpu_idle_pct":                1.00,
    "mds_cpu_total_used_pct":          1.00,
    "mds_load_avg_1m":                 0.10,
    "mds_load_avg_5m":                 0.05,
    "mds_load_avg_15m":                0.03,
    "mds_mem_used_pct":                0.50,
    "cpu_history_1m_avg_pct":          1.00,
    "cpu_history_5m_avg_pct":          0.80,
    "cpu_history_15m_avg_pct":         0.50,
    "cpu_history_peak_60s_pct":        2.00,
}
# Minimum std applied to any *_delta feature whose healthy std ≈ 0.
_DELTA_FEATURE_MIN_STD = 0.30

# Severity temporal shapes for synthetic blocks.
# 'linear' weighted 3× to keep it the most common shape.
SEVERITY_SHAPES = ["linear", "linear", "linear", "step", "peak_late", "sudden", "slow_burn"]


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _float(v, default=0.0):
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _parse_ts(ts_str):
    """Parse ISO timestamp, strip tz for relative comparisons."""
    ts_str = ts_str.strip()
    # Strip trailing Z (UTC marker)
    if ts_str.endswith("Z"):
        ts_str = ts_str[:-1]
    if "+" in ts_str:
        ts_str = ts_str[: ts_str.index("+")]
    try:
        return datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%S.%f")
    except ValueError:
        return datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%S")


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1:  Read long CSV → per-(ts, host) aggregated dict
# ─────────────────────────────────────────────────────────────────────────────

def _read_long_csv(path):
    """Read a long-format CSV and return list of row dicts."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _aggregate_to_host_level(long_rows):
    """
    Aggregate per-VSAN long rows → per-(ts, host) wide dict.

    Rules:
      - Global metrics (vsan=0): take vsan=0 value, ignore vsan>=1 copies
      - _AGG_MIN metrics: min across vsan>=1
      - _AGG_MAX metrics: max across vsan>=1
      - Everything else: sum across vsan>=1
      - If a metric appears ONLY at vsan>=1 for some hosts but at vsan=0
        for others (e.g. fcns_total_entries), handle both cases.
    """
    # Group: (ts, host) → {metric → {vsan → value}}
    groups = defaultdict(lambda: defaultdict(dict))
    for row in long_rows:
        key = (row["ts"], row["host"])
        vsan = int(row["vsan"])
        metric = row["metric"]
        value = _float(row["value"])
        groups[key][metric][vsan] = value

    # Aggregate to flat {metric: value}
    result = {}  # (ts, host) → {metric: value}
    for (ts, host), metric_dict in groups.items():
        flat = {}
        for metric, vsan_vals in metric_dict.items():
            if metric in _GLOBAL_METRICS:
                # Prefer vsan=0 if available, else take max-vsan value
                if 0 in vsan_vals:
                    flat[metric] = vsan_vals[0]
                else:
                    # Fallback: sum across all available VSANs
                    flat[metric] = sum(vsan_vals.values())
            elif metric in _AGG_MIN:
                per_vsan = [v for vsid, v in vsan_vals.items() if vsid > 0]
                if per_vsan:
                    flat[metric] = min(per_vsan)
                elif 0 in vsan_vals:
                    flat[metric] = vsan_vals[0]
                else:
                    flat[metric] = 0.0
            elif metric in _AGG_MAX:
                per_vsan = [v for vsid, v in vsan_vals.items() if vsid > 0]
                if per_vsan:
                    flat[metric] = max(per_vsan)
                elif 0 in vsan_vals:
                    flat[metric] = vsan_vals[0]
                else:
                    flat[metric] = 0.0
            else:
                # SUM across vsan>=1 (skip vsan=0 to avoid double-counting)
                per_vsan = [v for vsid, v in vsan_vals.items() if vsid > 0]
                if per_vsan:
                    flat[metric] = sum(per_vsan)
                elif 0 in vsan_vals:
                    flat[metric] = vsan_vals[0]
                else:
                    flat[metric] = 0.0
        result[(ts, host)] = flat
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2:  Pivot + merge dynamic & config
# ─────────────────────────────────────────────────────────────────────────────

def _build_wide_df(dynamic_agg, config_agg, all_dynamic_metrics, all_config_metrics):
    """
    Build wide-format rows.  Config values are forward-filled from the
    nearest config snapshot <= the dynamic timestamp for each host.
    """
    # Build sorted config timeline per host
    config_timeline = defaultdict(list)  # host → [(ts_dt, {metric: val})]
    for (ts, host), vals in config_agg.items():
        config_timeline[host].append((_parse_ts(ts), vals))
    for host in config_timeline:
        config_timeline[host].sort(key=lambda x: x[0])

    def _get_config(host, ts_dt):
        """Forward-fill: find latest config snapshot <= ts_dt."""
        timeline = config_timeline.get(host, [])
        best = {}
        for cfg_ts, cfg_vals in timeline:
            if cfg_ts <= ts_dt:
                best = cfg_vals
            else:
                break
        return best

    # Build rows sorted by (host, ts)
    keys = sorted(dynamic_agg.keys(), key=lambda k: (k[1], k[0]))
    rows = []
    for ts, host in keys:
        ts_dt = _parse_ts(ts)
        row = {"ts": ts, "host": host}

        # Dynamic metrics
        dvals = dynamic_agg[(ts, host)]
        for m in all_dynamic_metrics:
            row[m] = dvals.get(m, 0.0)

        # Config metrics (forward-filled)
        cfg = _get_config(host, ts_dt)
        for m in all_config_metrics:
            row[m] = cfg.get(m, 0.0)

        rows.append(row)

    return rows


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 3:  Compute deltas for counter metrics
# ─────────────────────────────────────────────────────────────────────────────

def _compute_deltas(rows):
    """
    For each host, sort by time and compute per-poll deltas for counter
    metrics.  First row of each host gets delta = 0.
    Negative deltas (counter reset) are clamped to 0.
    """
    # Group by host
    by_host = defaultdict(list)
    for row in rows:
        by_host[row["host"]].append(row)

    result = []
    for host in sorted(by_host.keys()):
        host_rows = sorted(by_host[host], key=lambda r: r["ts"])
        prev = None
        for row in host_rows:
            row_out = dict(row)
            for cm in COUNTER_METRICS:
                delta_col = cm + "_delta"
                cur = row.get(cm, 0.0)
                if prev is not None:
                    d = cur - prev.get(cm, 0.0)
                    row_out[delta_col] = max(0.0, d)   # clamp counter resets
                else:
                    row_out[delta_col] = 0.0
            result.append(row_out)
            prev = row

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 4:  Rolling / derived features
# ─────────────────────────────────────────────────────────────────────────────

def _compute_rolling(rows, cadence_sec=120):
    """
    Compute rolling features using a 5-minute window (~3 polls at 120s cadence).
    """
    by_host = defaultdict(list)
    for row in rows:
        by_host[row["host"]].append(row)

    result = []
    for host in sorted(by_host.keys()):
        host_rows = sorted(by_host[host], key=lambda r: r["ts"])
        n = len(host_rows)

        # Determine window: 5 min / cadence (at least 2 polls)
        window = max(2, int(300 / cadence_sec))

        for i, row in enumerate(host_rows):
            row_out = dict(row)
            # Window slice
            start = max(0, i - window + 1)
            win = host_rows[start: i + 1]

            # fspf_spf_rate_5m
            row_out["fspf_spf_rate_5m"] = sum(
                r.get("fspf_spf_computations_delta", 0.0) for r in win
            )

            # fspf_error_rate_5m
            row_out["fspf_error_rate_5m"] = sum(
                r.get("fspf_rx_error_packets_delta", 0.0)
                + r.get("fspf_checksum_errors_delta", 0.0)
                + r.get("fspf_tx_retransmitted_lsu_delta", 0.0)
                for r in win
            )

            # rscn_total_sent_rate_5m
            row_out["rscn_total_sent_rate_5m"] = sum(
                r.get("rscn_sw_rscn_sent_delta", 0.0)
                + r.get("rscn_rscn_sent_delta", 0.0)
                for r in win
            )

            # zone_reject_rate_5m
            row_out["zone_reject_rate_5m"] = sum(
                r.get("zone_merge_rejects_recvd_delta", 0.0)
                + r.get("zone_merge_rejects_sent_delta", 0.0)
                + r.get("zone_change_rejects_recvd_delta", 0.0)
                + r.get("zone_change_rejects_sent_delta", 0.0)
                for r in win
            )

            # fcns_reject_rate_5m
            row_out["fcns_reject_rate_5m"] = sum(
                r.get("fcns_reject_responses_sent_delta", 0.0) for r in win
            )

            # flogi_change_3poll
            lookback = min(3, i)
            row_out["flogi_change_3poll"] = (
                row.get("flogi_total", 0.0)
                - host_rows[max(0, i - lookback)].get("flogi_total", 0.0)
            )

            # fspf_spf_sustained_3poll  (1 if delta > 0 in all of last 3 polls)
            recent = host_rows[max(0, i - 2): i + 1]
            row_out["fspf_spf_sustained_3poll"] = 1.0 if (
                len(recent) >= 3
                and all(r.get("fspf_spf_computations_delta", 0.0) > 0 for r in recent)
            ) else 0.0

            # fcdomain_instability_5m
            row_out["fcdomain_instability_5m"] = sum(
                r.get("fcdomain_disruptive_reconfigs_delta", 0.0)
                + r.get("fcdomain_principal_switch_selections_delta", 0.0)
                for r in win
            )

            # ── New derived features from Excel Sheet1 ───────────────────

            # flogi_churn_rate_5m  (Excel R13: |change in flogi_total| over window)
            first_flogi = win[0].get("flogi_total", 0.0)
            last_flogi = row.get("flogi_total", 0.0)
            row_out["flogi_churn_rate_5m"] = abs(last_flogi - first_flogi)

            # fcns_flogi_delta  (Excel R14: mismatch = stale name-server)
            fcns_v = row.get("fcns_total_entries", 0.0)
            flogi_v = row.get("flogi_total", 0.0)
            row_out["fcns_flogi_delta"] = abs(fcns_v - flogi_v)

            # fspf_adjacency_instability_5m (Excel R22: neighbor transitions)
            # Uses fspf_intf_dead_expiry_total (sampler's aggregated name)
            row_out["fspf_adjacency_instability_5m"] = sum(
                r.get("fspf_intf_dead_expiry_total_delta", 0.0) for r in win
            )

            # fspf_dead_interval_rate_5m (Excel R24: dead interval expiry)
            row_out["fspf_dead_interval_rate_5m"] = sum(
                r.get("fspf_intf_dead_expiry_total_delta", 0.0) for r in win
            )

            # fspf_lsdb_change_rate_5m (Excel R19: LSDB update rate)
            # Uses fspf_intf_rx_error_total as proxy (sampler doesn't have
            # per-LSDB-change counter; rx_error is closest instability signal)
            row_out["fspf_lsdb_change_rate_5m"] = sum(
                r.get("fspf_intf_rx_error_total_delta", 0.0) for r in win
            )

            # fcns_dereg_rate_5m (Excel Sheet2 R16: deregistration rate)
            # Uses fcns_registration_requests_received (sampler's name for
            # combined reg/dereg counter; dereg is tracked separately in FCNS stats)
            row_out["fcns_dereg_rate_5m"] = sum(
                r.get("fcns_registration_requests_received_delta", 0.0)
                for r in win
            )

            # rscn_reject_rate_5m (RSCN RJT sent + received)
            row_out["rscn_reject_rate_5m"] = sum(
                r.get("rscn_sw_rscn_rjt_sent_delta", 0.0)
                + r.get("rscn_sw_rscn_rjt_received_delta", 0.0)
                + r.get("rscn_rscn_rjt_sent_delta", 0.0)
                + r.get("rscn_rscn_rjt_received_delta", 0.0)
                for r in win
            )

            # zone_merge_activity_5m (total merge activity)
            row_out["zone_merge_activity_5m"] = sum(
                r.get("zone_merge_requests_recvd_delta", 0.0)
                + r.get("zone_merge_requests_sent_delta", 0.0)
                + r.get("zone_merge_accepts_recvd_delta", 0.0)
                + r.get("zone_merge_accepts_sent_delta", 0.0)
                + r.get("zone_merge_rejects_recvd_delta", 0.0)
                + r.get("zone_merge_rejects_sent_delta", 0.0)
                for r in win
            )

            # ── New rolling features: interface/FC2/logging ──────────────

            # intf_error_rate_5m — CRC + errors + zone drops + timeout + credit loss
            row_out["intf_error_rate_5m"] = sum(
                r.get("intf_ctr_crc_fcs_delta", 0.0)
                + r.get("intf_ctr_input_errors_delta", 0.0)
                + r.get("intf_ctr_output_errors_delta", 0.0)
                + r.get("intf_ctr_zone_drops_delta", 0.0)
                + r.get("intf_ctr_timeout_discards_delta", 0.0)
                + r.get("intf_ctr_credit_loss_delta", 0.0)
                for r in win
            )

            # link_flap_rate_5m — link failures + sync losses + signal losses
            row_out["link_flap_rate_5m"] = sum(
                r.get("intf_ctr_link_failures_delta", 0.0)
                + r.get("intf_ctr_sync_losses_delta", 0.0)
                + r.get("intf_ctr_signal_losses_delta", 0.0)
                for r in win
            )

            # fc2_drop_rate_5m — FC2-layer TX/RX drops + TX errors
            row_out["fc2_drop_rate_5m"] = sum(
                r.get("fc2_total_txdrop_delta", 0.0)
                + r.get("fc2_total_rxdrop_delta", 0.0)
                + r.get("fc2_total_txerr_delta", 0.0)
                for r in win
            )

            # log_error_burst_5m — severity-3 (ERROR) log lines over window
            row_out["log_error_burst_5m"] = sum(
                r.get("log_severity_3_error", 0.0) for r in win
            )

            # sfp_rx_degraded_3poll — 1 if Rx power dropped >2 dBm over last 3 polls
            if i >= 2:
                sfp_old = host_rows[i - 2].get("sfp_rx_power_dBm", 0.0)
                sfp_now = row.get("sfp_rx_power_dBm", 0.0)
                row_out["sfp_rx_degraded_3poll"] = (
                    1.0 if (sfp_old != 0.0 and (sfp_old - sfp_now) > 2.0) else 0.0
                )
            else:
                row_out["sfp_rx_degraded_3poll"] = 0.0

            # ── New: environment / power / module / system resource derived ──

            # env_temp_delta — airflow health indicator (outlet - inlet)
            outlet = row.get("env_outlet_temp_max", 0.0)
            inlet = row.get("env_inlet_temp_max", 0.0)
            row_out["env_temp_delta"] = outlet - inlet if (outlet > 0 and inlet > 0) else 0.0

            # power_margin_pct — (available - allocated) / available * 100
            avail = row.get("env_power_available_w", 0.0)
            alloc = row.get("env_power_allocated_w", 0.0)
            row_out["power_margin_pct"] = (
                (avail - alloc) / avail * 100.0 if avail > 0 else 100.0
            )

            # module_health_pct — (active + standby) / total * 100
            m_total = row.get("module_total", 0.0)
            m_active = row.get("module_active", 0.0)
            m_standby = row.get("module_standby", 0.0)
            row_out["module_health_pct"] = (
                (m_active + m_standby) / m_total * 100.0 if m_total > 0 else 100.0
            )

            # fspf_adjacency_ratio — fspf_intf_full_count / fspf_intf_count
            intf_cnt = row.get("fspf_intf_count", 0.0)
            full_cnt = row.get("fspf_intf_full_count", 0.0)
            row_out["fspf_adjacency_ratio"] = (
                full_cnt / intf_cnt if intf_cnt > 0 else 1.0
            )

            # mem_pressure_pct — real memory usage excluding buffers/cache
            mem_used = row.get("mds_mem_used_kb", 0.0)
            mem_total = row.get("mds_mem_total_kb", 0.0)
            mem_buf = row.get("mds_mem_buffers_kb", 0.0)
            mem_cache = row.get("mds_mem_cache_kb", 0.0)
            row_out["mem_pressure_pct"] = (
                (mem_used - mem_buf - mem_cache) / mem_total * 100.0
                if mem_total > 0 else 0.0
            )

            # cpu_load_trend_5m — rising load signal
            load5 = row.get("mds_load_avg_5m", 0.0)
            load15 = row.get("mds_load_avg_15m", 0.0)
            row_out["cpu_load_trend_5m"] = load5 - load15

            result.append(row_out)

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 5:  Label real data  (all healthy)
# ─────────────────────────────────────────────────────────────────────────────

def _label_real(rows):
    """All real data is from healthy switches → target=0."""
    for row in rows:
        for lbl in SUB_LABELS:
            row[lbl] = 0
        row["target"] = 0
        row["source"] = "real"
    return rows


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 6:  Generate synthetic unhealthy data
# ─────────────────────────────────────────────────────────────────────────────

def _get_host_stats(rows, host):
    """Compute per-host mean/std for key gauge metrics (for noise calibration)."""
    host_rows = [r for r in rows if r["host"] == host]
    stats = {}
    for col in GAUGE_FEATURES + DELTA_FEATURES:
        vals = [_float(r.get(col, 0)) for r in host_rows]
        n = len(vals)
        if n == 0:
            stats[col] = (0.0, 1.0)
            continue
        mu = sum(vals) / n
        if n > 1:
            var = sum((v - mu) ** 2 for v in vals) / n
            std = var ** 0.5
        else:
            std = 0.0
        stats[col] = (mu, max(std, 1e-6))
    return stats


# Module-level AR(1) noise carry state. Reset once per synthetic block via
# _reset_ar1_state() (called inside _clone_block) so correlation is intra-block only.
_AR1_STATE = {}


def _reset_ar1_state():
    """Reset inter-poll noise state. Call at the start of each new synthetic block."""
    global _AR1_STATE
    _AR1_STATE = {}


def _severity_ramp(j, n, base=0.3, top=1.0, shape="linear"):
    """
    Severity value at step j of an n-step block.

    Shapes:
      linear    – steady linear ramp from base to top (most common)
      step      – stays at base until midpoint, then jumps to top
      peak_late – quadratic (accelerating) ramp; most severity at end
      sudden    – sharp onset at j=1, sustains near top for remainder
      slow_burn – sqrt ramp: fast initial rise then plateaus near top
    """
    if n <= 1:
        return float(top)
    t = j / (n - 1)
    if shape == "linear":
        return base + (top - base) * t
    elif shape == "step":
        return top if j >= n // 2 else base
    elif shape == "peak_late":
        return base + (top - base) * (t * t)
    elif shape == "sudden":
        return (base * 0.5) if j == 0 else (base + (top - base) * min(1.0, t * 3.0))
    elif shape == "slow_burn":
        return base + (top - base) * (t ** 0.5)
    return base + (top - base) * t


def _inject_noise(row, cols, stats, scale=0.05):
    """
    Inject per-feature Gaussian noise into a synthetic row.

    Improvements:
      - Binary flags (0/1) are skipped — no continuous perturbation
      - Near-zero delta features get a minimum std floor so they are not
        frozen at 0 (common when healthy baseline has all-zero deltas)
      - Integer count features are rounded to nearest integer after noise
      - AR(1) intra-block correlation: persists 55% of previous step's
        noise (alpha=0.55), making consecutive polls more realistically
        correlated.  State is reset per block via _reset_ar1_state().
      - Per-call scale jitter (±20%) diversifies noise magnitude across blocks
      - Occasional lognormal scale spike (5% chance) models sensor bursts
    """
    global _AR1_STATE
    # Per-call jitter: ±20% variation on the base scale
    effective_scale = scale * random.uniform(0.80, 1.20)
    # 5% chance of a lognormal-scale burst (heavy-tail sensor noise)
    if random.random() < 0.05:
        effective_scale *= random.lognormvariate(0.0, 0.5)
    for col in cols:
        # Skip binary flags entirely
        if col in _BINARY_FEATURES:
            continue
        mu, std = stats.get(col, (0.0, 1.0))
        # Apply minimum std floor: delta features that are 0 in healthy
        # baseline get at least _DELTA_FEATURE_MIN_STD so background
        # channels carry realistic low-level activity.
        min_std = _FEATURE_MIN_STD.get(
            col, _DELTA_FEATURE_MIN_STD if col.endswith("_delta") else 0.0
        )
        effective_std = max(std, min_std)
        # AR(1) correlated noise: alpha=0.55 persistence across polls.
        # Innovation is an 80/20 Gaussian-Laplace mixture — heavier tails
        # than pure Gaussian, improving rare-event generalisation.
        prev = _AR1_STATE.get(col, 0.0)
        if random.random() < 0.20:
            # Laplace draw: zero-mean, variance=2 (spread ≈ √2 × Gaussian)
            u = random.random()
            u = max(1e-9, min(1.0 - 1e-9, u))
            sign = 1.0 if u >= 0.5 else -1.0
            innov = -sign * math.log(1.0 - 2.0 * abs(u - 0.5))
        else:
            innov = random.gauss(0, 1.0)
        ar1 = 0.55 * prev + 0.45 * innov
        _AR1_STATE[col] = ar1
        val = _float(row.get(col, 0.0)) + ar1 * effective_std * effective_scale
        val = max(0.0, val)
        # Round discrete count features to keep them integer-valued
        if col in _INTEGER_COUNT_FEATURES:
            val = float(round(val))
        row[col] = val


def _generate_synthetic(rows, frac=0.15, seed=42):
    """
    Generate synthetic unhealthy rows by cloning real data and injecting
    degraded patterns for 16 failure modes (including environment) plus
    cascade multi-mode combinations.

    Each mode clones a contiguous block of 3-7 polls (variable size) and
    progressively injects the degraded signal so rolling features also show
    the anomaly.  Noise scale varies per failure mode to reflect each mode's
    realistic measurement variability.
    """
    random.seed(seed)

    # Per-mode noise scale: higher for bursty/imprecise measurements,
    # lower for precise hardware gauges (SFP, temperature).
    _MODE_NOISE_SCALE = {
        "fspf_instability":      0.18,
        "rscn_storm":            0.20,   # RSCN bursts are very noisy
        "zone_failure":          0.14,
        "flogi_loss":            0.15,
        "fcns_errors":           0.15,
        "sma_alarm":             0.12,
        "fcdomain_instability":  0.16,
        "zone_merge_failure":    0.14,
        "fspf_adjacency_loss":   0.18,
        "multi_protocol_cascade": 0.22,  # cascades are inherently noisy
        "link_errors":           0.16,
        "sfp_degraded":          0.10,   # SFP readings are precise
        "fc2_drops":             0.18,
        "port_flap":             0.20,
        "env_thermal":           0.10,   # temperature sensors are precise
        "env_power":             0.12,
        "cascade_combo":         0.22,   # new: combined-mode cascades
        "hard_neg":              0.06,
    }

    # Group real rows by host (sorted by time)
    by_host = defaultdict(list)
    for row in rows:
        by_host[row["host"]].append(row)
    for host in by_host:
        by_host[host].sort(key=lambda r: r["ts"])

    hosts = sorted(by_host.keys())
    n_real = len(rows)
    n_target = int(n_real * frac)

    # Allocate synthetic rows roughly evenly across 16 failure modes
    n_per_mode = max(1, n_target // 16)

    synth_rows = []

    def _clone_block(host, block_size=None):
        """Clone a random contiguous block from the host's timeline.

        Block size is drawn uniformly from [3, 7] when not specified,
        giving variable-length degradation episodes that better represent
        real switch fault durations.
        """
        _reset_ar1_state()  # reset AR(1) noise carry state for each new synthetic block
        hr = by_host[host]
        n = len(hr)
        if block_size is None:
            block_size = random.randint(3, 7)  # variable episode length
        if n < block_size:
            block_size = n
        start = random.randint(n // 3, n - block_size)  # avoid first 1/3 (delta=0 rows)
        block = [deepcopy(r) for r in hr[start: start + block_size]]
        # Shift timestamps slightly to avoid exact duplicates
        for j, r in enumerate(block):
            ts_dt = _parse_ts(r["ts"])
            ts_dt = ts_dt + timedelta(seconds=j * 0.001)
            r["ts"] = ts_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
        return block

    # ── Mode 1: FSPF Instability ─────────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            row["fspf_spf_computations_delta"] = random.uniform(5, 50) * severity
            row["fspf_tx_retransmitted_lsu_delta"] = random.uniform(1, 20) * severity
            row["fspf_rx_error_packets_delta"] = random.uniform(0, 10) * severity
            row["fspf_checksum_errors_delta"] = random.uniform(0, 5) * severity
            if random.random() < 0.3 * severity:
                row["fspf_operational_up"] = 0.0
            row["fspf_spf_rate_5m"] = sum(
                r.get("fspf_spf_computations_delta", 0.0) for r in block[:j + 1])
            row["fspf_error_rate_5m"] = sum(
                r.get("fspf_rx_error_packets_delta", 0.0)
                + r.get("fspf_checksum_errors_delta", 0.0)
                + r.get("fspf_tx_retransmitted_lsu_delta", 0.0)
                for r in block[:j + 1])
            if j >= 2:
                row["fspf_spf_sustained_3poll"] = 1.0
            # Correlated FSPF log events
            row["log_fspf_events"] = _float(row.get("log_fspf_events", 0.0)) + \
                random.uniform(3, 20) * severity
            row["log_severity_4_warning"] = _float(row.get("log_severity_4_warning", 0.0)) + \
                random.uniform(1, 10) * severity
            row["label_fspf_instability"] = 1
            row["target"] = 1
            row["source"] = "synth_fspf_instability"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 2: RSCN Storm ───────────────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            rscn_burst = random.uniform(100, 2000) * severity
            row["rscn_sw_rscn_sent_delta"] = rscn_burst
            row["rscn_sw_rscn_received_delta"] = rscn_burst * random.uniform(0.6, 1.0)
            row["rscn_sw_rscn_acc_sent_delta"] = rscn_burst * random.uniform(0.5, 0.9)
            row["rscn_sw_rscn_acc_received_delta"] = rscn_burst * random.uniform(0.5, 0.9)
            if random.random() < 0.2 * severity:
                row["rscn_sw_rscn_rjt_sent_delta"] = random.uniform(1, 50)
            # Non-SW-RSCN also spike during storms
            row["rscn_rscn_sent_delta"] = rscn_burst * random.uniform(0.3, 0.8)
            row["rscn_rscn_received_delta"] = rscn_burst * random.uniform(0.2, 0.7)
            row["rscn_rscn_acc_sent_delta"] = rscn_burst * random.uniform(0.2, 0.6)
            row["rscn_rscn_acc_received_delta"] = rscn_burst * random.uniform(0.2, 0.6)
            # CSWR (change-scope) may follow
            if random.random() < 0.4 * severity:
                row["rscn_cswr_sent_delta"] = random.uniform(5, 100) * severity
                row["rscn_cswr_received_delta"] = random.uniform(5, 80) * severity
            # Correlated log events
            row["log_severity_4_warning"] = _float(row.get("log_severity_4_warning", 0.0)) + \
                random.uniform(5, 30) * severity
            row["rscn_total_sent_rate_5m"] = sum(
                r.get("rscn_sw_rscn_sent_delta", 0.0)
                + r.get("rscn_rscn_sent_delta", 0.0)
                for r in block[:j + 1])
            row["label_rscn_storm"] = 1
            row["target"] = 1
            row["source"] = "synth_rscn_storm"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 3: Zone Merge Failure ───────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.4, shape=shape)
            row["zone_merge_rejects_recvd_delta"] = random.uniform(1, 20) * severity
            row["zone_merge_rejects_sent_delta"] = random.uniform(1, 15) * severity
            row["zone_merge_requests_recvd_delta"] = random.uniform(2, 30) * severity
            row["zone_merge_requests_sent_delta"] = random.uniform(2, 25) * severity
            if random.random() < 0.4 * severity:
                row["zone_active_db_available"] = 0.0
            row["zone_reject_rate_5m"] = sum(
                r.get("zone_merge_rejects_recvd_delta", 0.0)
                + r.get("zone_merge_rejects_sent_delta", 0.0)
                + r.get("zone_change_rejects_recvd_delta", 0.0)
                + r.get("zone_change_rejects_sent_delta", 0.0)
                for r in block[:j + 1])
            row["label_zone_failure"] = 1
            row["target"] = 1
            row["source"] = "synth_zone_failure"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 4: FLOGI Loss ──────────────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        base_flogi = _float(block[0].get("flogi_total", 3.0))
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            drop = int(math.ceil(base_flogi * severity * random.uniform(0.3, 0.9)))
            new_flogi = max(0, int(base_flogi) - drop)
            row["flogi_total"] = float(new_flogi)
            row["flogi_distinct_port_names"] = float(max(0, new_flogi - random.randint(0, 1)))
            row["flogi_distinct_node_names"] = float(max(0, new_flogi - random.randint(0, 2)))
            row["flogi_change_3poll"] = float(new_flogi - base_flogi)
            # FCNS entries may also drop
            row["fcns_total_entries"] = max(0.0,
                _float(row.get("fcns_total_entries", 0.0)) - drop * random.uniform(0.5, 1.5))
            row["label_flogi_loss"] = 1
            row["target"] = 1
            row["source"] = "synth_flogi_loss"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                 if not m.startswith("flogi") and m != "fcns_total_entries"],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 5: FCNS Errors ──────────────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            row["fcns_reject_responses_sent_delta"] = random.uniform(5, 100) * severity
            # Deregistration requests also spike during FCNS issues
            row["fcns_deregistration_requests_received_delta"] = random.uniform(2, 40) * severity
            row["fcns_reject_rate_5m"] = sum(
                r.get("fcns_reject_responses_sent_delta", 0.0) for r in block[:j + 1])
            row["fcns_dereg_rate_5m"] = sum(
                r.get("fcns_deregistration_requests_received_delta", 0.0)
                for r in block[:j + 1])
            row["label_fcns_errors"] = 1
            row["target"] = 1
            row["source"] = "synth_fcns_errors"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 6: SMA Alarm Spike ──────────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        base_sma = _float(block[0].get("sma_total_events", 0.0))
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.4, shape=shape)
            spike = random.uniform(20, 200) * severity
            row["sma_total_events"] = base_sma + spike
            row["sma_alarm_events"] = spike * random.uniform(0.5, 0.9)
            row["sma_warning_events"] = spike * random.uniform(0.1, 0.3)
            row["sma_distinct_counters"] = max(
                _float(row.get("sma_distinct_counters", 0.0)),
                random.uniform(3, 10) * severity)
            row["sma_distinct_entities"] = max(
                _float(row.get("sma_distinct_entities", 0.0)),
                random.uniform(2, 8) * severity)
            row["sma_policy_with_events"] = 1.0
            row["label_sma_alarm"] = 1
            row["target"] = 1
            row["source"] = "synth_sma_alarm"
            _inject_noise(row, [m for m in GAUGE_FEATURES if not m.startswith("sma_")],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 7: FCDOMAIN Instability ─────────────────────────────────────
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            row["fcdomain_disruptive_reconfigs_delta"] = random.uniform(1, 10) * severity
            row["fcdomain_principal_switch_selections_delta"] = random.uniform(1, 5) * severity
            row["fcdomain_non_disruptive_reconfigs_delta"] = random.uniform(0, 8) * severity
            row["fcdomain_state_stable"] = 0.0 if random.random() < 0.5 * severity else 1.0
            row["fcdomain_instability_5m"] = sum(
                r.get("fcdomain_disruptive_reconfigs_delta", 0.0)
                + r.get("fcdomain_principal_switch_selections_delta", 0.0)
                for r in block[:j + 1])
            row["label_fcdomain_instability"] = 1
            row["target"] = 1
            row["source"] = "synth_fcdomain_instability"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 8: Zone Merge Failure  (Excel R7-R9) ────────────────────────
    # Merge status goes to failure, distribution status goes to error,
    # zone reject counters spike, active DB may become unavailable.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.4, shape=shape)
            # Excel R7: Merge failure
            row["zone_merge_status_ok"] = 0.0
            # Excel R9: Distribution error (may lag behind merge)
            if j >= 1 or random.random() < 0.3:
                row["zone_distribution_ok"] = 0.0
            # Zone merge reject counters spike
            row["zone_merge_rejects_recvd_delta"] = random.uniform(3, 40) * severity
            row["zone_merge_rejects_sent_delta"] = random.uniform(2, 30) * severity
            row["zone_merge_requests_recvd_delta"] = random.uniform(5, 50) * severity
            row["zone_change_rejects_recvd_delta"] = random.uniform(1, 20) * severity
            # Rolling features
            row["zone_reject_rate_5m"] = sum(
                r.get("zone_merge_rejects_recvd_delta", 0.0)
                + r.get("zone_merge_rejects_sent_delta", 0.0)
                + r.get("zone_change_rejects_recvd_delta", 0.0)
                + r.get("zone_change_rejects_sent_delta", 0.0)
                for r in block[:j + 1])
            row["zone_merge_activity_5m"] = sum(
                r.get("zone_merge_requests_recvd_delta", 0.0)
                + r.get("zone_merge_requests_sent_delta", 0.0)
                + r.get("zone_merge_accepts_recvd_delta", 0.0)
                + r.get("zone_merge_accepts_sent_delta", 0.0)
                + r.get("zone_merge_rejects_recvd_delta", 0.0)
                + r.get("zone_merge_rejects_sent_delta", 0.0)
                for r in block[:j + 1])
            # Active DB may become unavailable in severe merge failures
            if random.random() < 0.4 * severity:
                row["zone_active_db_available"] = 0.0
            # RSCNs often follow zone changes
            row["rscn_sw_rscn_sent_delta"] = random.uniform(5, 80) * severity
            row["rscn_total_sent_rate_5m"] = sum(
                r.get("rscn_sw_rscn_sent_delta", 0.0)
                + r.get("rscn_rscn_sent_delta", 0.0)
                for r in block[:j + 1])
            # Zone RSCNs and log zone events
            row["zone_rscn_sent_delta"] = random.uniform(3, 50) * severity
            row["log_zone_events"] = _float(row.get("log_zone_events", 0.0)) + \
                random.uniform(5, 30) * severity
            row["log_severity_4_warning"] = _float(row.get("log_severity_4_warning", 0.0)) + \
                random.uniform(2, 10) * severity
            row["label_zone_merge_failure"] = 1
            row["label_zone_failure"] = 1
            row["target"] = 1
            row["source"] = "synth_zone_merge_failure"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 9: FSPF Adjacency Loss  (Excel R22-R24) ────────────────────
    # ISL going down: dead interval expiry → neighbor transition →
    # LSDB change → SPF recomputation cascade. Per Excel: dead_interval
    # expiry is the most severe FSPF event.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            # Dead interval expiry (Excel R24: most severe)
            row["fspf_dead_interval_expiry_delta"] = random.uniform(1, 8) * severity
            # Neighbor state transitions (Excel R22: >2/min = ISL instability)
            row["fspf_nbr_state_transitions_delta"] = random.uniform(2, 15) * severity
            # LSDB changes follow (Excel R19: >10/min = abnormal)
            row["fspf_lsdb_change_count_delta"] = random.uniform(5, 50) * severity
            # SPF recomputation cascade (Excel R17: rate >1/min = instability)
            row["fspf_spf_computations_delta"] = random.uniform(3, 30) * severity
            # Retransmit surge
            row["fspf_retransmit_count_delta"] = random.uniform(2, 20) * severity
            row["fspf_tx_retransmitted_lsu_delta"] = random.uniform(1, 15) * severity
            # Error packets from adjacency churn
            row["fspf_rx_error_packets_delta"] = random.uniform(0, 8) * severity
            # Operational state may go down
            if random.random() < 0.3 * severity:
                row["fspf_operational_up"] = 0.0
            # Rolling features
            row["fspf_adjacency_instability_5m"] = sum(
                r.get("fspf_nbr_state_transitions_delta", 0.0) for r in block[:j + 1])
            row["fspf_dead_interval_rate_5m"] = sum(
                r.get("fspf_dead_interval_expiry_delta", 0.0) for r in block[:j + 1])
            row["fspf_lsdb_change_rate_5m"] = sum(
                r.get("fspf_lsdb_change_count_delta", 0.0) for r in block[:j + 1])
            row["fspf_spf_rate_5m"] = sum(
                r.get("fspf_spf_computations_delta", 0.0) for r in block[:j + 1])
            row["fspf_error_rate_5m"] = sum(
                r.get("fspf_rx_error_packets_delta", 0.0)
                + r.get("fspf_checksum_errors_delta", 0.0)
                + r.get("fspf_tx_retransmitted_lsu_delta", 0.0)
                for r in block[:j + 1])
            if j >= 2:
                row["fspf_spf_sustained_3poll"] = 1.0
            row["label_fspf_adjacency_loss"] = 1
            row["label_fspf_instability"] = 1
            row["target"] = 1
            row["source"] = "synth_fspf_adjacency_loss"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 10: Multi-Protocol Cascade ──────────────────────────────────
    # Fabric-wide event: FSPF instability triggers RSCN storm, FCNS churn,
    # zone merge issues, SMA alarm spikes — all simultaneously.
    # This trains the model to recognise correlated multi-protocol events
    # as the highest-severity failures.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        base_flogi = _float(block[0].get("flogi_total", 3.0))
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.5, shape=shape)
            # FSPF instability
            row["fspf_spf_computations_delta"] = random.uniform(10, 60) * severity
            row["fspf_nbr_state_transitions_delta"] = random.uniform(2, 10) * severity
            row["fspf_dead_interval_expiry_delta"] = random.uniform(0, 5) * severity
            row["fspf_lsdb_change_count_delta"] = random.uniform(5, 40) * severity
            row["fspf_rx_error_packets_delta"] = random.uniform(1, 15) * severity
            if random.random() < 0.4 * severity:
                row["fspf_operational_up"] = 0.0
            # RSCN storm
            rscn_burst = random.uniform(200, 3000) * severity
            row["rscn_sw_rscn_sent_delta"] = rscn_burst
            row["rscn_sw_rscn_received_delta"] = rscn_burst * random.uniform(0.5, 0.9)
            # FCNS churn
            row["fcns_reject_responses_sent_delta"] = random.uniform(10, 80) * severity
            row["fcns_deregistration_requests_received_delta"] = random.uniform(5, 50) * severity
            # FLOGI loss
            drop = int(math.ceil(base_flogi * severity * random.uniform(0.2, 0.5)))
            row["flogi_total"] = max(0, int(base_flogi) - drop)
            row["flogi_change_3poll"] = float(int(row["flogi_total"]) - int(base_flogi))
            # Zone merge failure
            if random.random() < 0.5 * severity:
                row["zone_merge_status_ok"] = 0.0
                row["zone_distribution_ok"] = 0.0
            row["zone_merge_rejects_recvd_delta"] = random.uniform(1, 15) * severity
            # FCDOMAIN instability
            row["fcdomain_disruptive_reconfigs_delta"] = random.uniform(0, 5) * severity
            row["fcdomain_state_stable"] = 0.0 if random.random() < 0.3 * severity else 1.0
            # SMA alarm spike
            row["sma_alarm_events"] = random.uniform(10, 100) * severity
            row["sma_total_events"] = _float(row.get("sma_total_events", 0.0)) + \
                row["sma_alarm_events"]
            # Rolling features
            row["fspf_spf_rate_5m"] = sum(
                r.get("fspf_spf_computations_delta", 0.0) for r in block[:j + 1])
            row["fspf_adjacency_instability_5m"] = sum(
                r.get("fspf_nbr_state_transitions_delta", 0.0) for r in block[:j + 1])
            row["fspf_dead_interval_rate_5m"] = sum(
                r.get("fspf_dead_interval_expiry_delta", 0.0) for r in block[:j + 1])
            row["fspf_lsdb_change_rate_5m"] = sum(
                r.get("fspf_lsdb_change_count_delta", 0.0) for r in block[:j + 1])
            row["rscn_total_sent_rate_5m"] = sum(
                r.get("rscn_sw_rscn_sent_delta", 0.0)
                + r.get("rscn_rscn_sent_delta", 0.0)
                for r in block[:j + 1])
            row["fcns_reject_rate_5m"] = sum(
                r.get("fcns_reject_responses_sent_delta", 0.0) for r in block[:j + 1])
            row["fcns_dereg_rate_5m"] = sum(
                r.get("fcns_deregistration_requests_received_delta", 0.0)
                for r in block[:j + 1])
            row["fcdomain_instability_5m"] = sum(
                r.get("fcdomain_disruptive_reconfigs_delta", 0.0)
                + r.get("fcdomain_principal_switch_selections_delta", 0.0)
                for r in block[:j + 1])
            row["flogi_churn_rate_5m"] = abs(
                _float(row.get("flogi_total", 0.0)) - base_flogi)
            if j >= 2:
                row["fspf_spf_sustained_3poll"] = 1.0
            row["label_multi_protocol_cascade"] = 1
            row["label_fspf_instability"] = 1
            row["label_rscn_storm"] = 1
            row["label_fcns_errors"] = 1
            row["target"] = 1
            row["source"] = "synth_multi_protocol_cascade"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 11: Link Errors  (Sheet1 R61-R65) ───────────────────────────
    # Flaky fibre / bad SFP on one port: CRC errors, FCS errors,
    # OLS/LRR/NOS primitives, credit loss, link failure events.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            row["intf_ctr_crc_fcs_delta"] = random.uniform(10, 2000) * severity
            row["intf_ctr_input_errors_delta"] = random.uniform(5, 500) * severity
            row["intf_ctr_link_failures_delta"] = random.uniform(1, 30) * severity
            row["intf_ctr_sync_losses_delta"] = random.uniform(1, 20) * severity
            row["intf_ctr_signal_losses_delta"] = random.uniform(0, 15) * severity
            row["intf_ctr_timeout_discards_delta"] = random.uniform(0, 50) * severity
            row["intf_ctr_credit_loss_delta"] = random.uniform(0, 10) * severity
            row["intf_ctr_input_ols_delta"] = random.uniform(5, 200) * severity
            row["intf_ctr_zone_drops_delta"] = random.uniform(0, 20) * severity
            row["intf_error_rate_5m"] = sum(
                r.get("intf_ctr_crc_fcs_delta", 0.0)
                + r.get("intf_ctr_input_errors_delta", 0.0)
                + r.get("intf_ctr_zone_drops_delta", 0.0)
                + r.get("intf_ctr_timeout_discards_delta", 0.0)
                + r.get("intf_ctr_credit_loss_delta", 0.0)
                for r in block[:j + 1])
            row["link_flap_rate_5m"] = sum(
                r.get("intf_ctr_link_failures_delta", 0.0)
                + r.get("intf_ctr_sync_losses_delta", 0.0)
                + r.get("intf_ctr_signal_losses_delta", 0.0)
                for r in block[:j + 1])
            row["log_link_events"] = random.uniform(5, 50) * severity
            row["log_error_burst_5m"] = row["log_link_events"] * 2
            # Correlated log severity spikes
            row["log_severity_3_error"] = _float(row.get("log_severity_3_error", 0.0)) + \
                random.uniform(5, 30) * severity
            row["log_severity_4_warning"] = _float(row.get("log_severity_4_warning", 0.0)) + \
                random.uniform(2, 15) * severity
            if severity > 0.7:
                row["log_severity_2_critical"] = _float(row.get("log_severity_2_critical", 0.0)) + \
                    random.uniform(1, 5)
            # Output-side errors may also spike (bidirectional link failure)
            row["intf_ctr_output_errors_delta"] = random.uniform(0, 100) * severity
            row["intf_ctr_output_discards_delta"] = random.uniform(0, 50) * severity
            row["intf_ctr_fib_drops_delta"] = random.uniform(0, 30) * severity
            row["label_link_errors"] = 1
            row["target"] = 1
            row["source"] = "synth_link_errors"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                if not m.startswith("intf_ctr") and m not in
                                   ("intf_bb_is_up", "sfp_present")], stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 12: SFP Degraded  (Sheet1 R66) ──────────────────────────────
    # SFP ageing / dirty connector / bend radius: Rx power drops toward
    # alarm threshold. Associated with rising CRC errors.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        base_rx = stats.get("sfp_rx_power_dBm", (-3.0, 1.0))[0]
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.2, shape=shape)
            # Rx power degrades — starts at baseline, trends toward -15 dBm
            row["sfp_rx_power_dBm"] = base_rx - (12.0 * severity * random.uniform(0.7, 1.0))
            row["sfp_tx_power_dBm"] = stats.get("sfp_tx_power_dBm", (-3.0, 1.0))[0] + random.uniform(-1.0, 0.5)
            row["sfp_temperature_C"] = stats.get("sfp_temperature_C", (40.0, 5.0))[0] + random.uniform(0, 15) * severity
            row["sfp_present"] = 1.0
            # Margin shrinks (alarm_low typically -15 dBm)
            row["sfp_rx_power_margin_dBm"] = row["sfp_rx_power_dBm"] - (-15.0)
            # SFP voltage and current may fluctuate under degradation
            row["sfp_voltage_V"] = _float(row.get("sfp_voltage_V", 3.3)) + \
                random.uniform(-0.3, 0.1) * severity
            row["sfp_current_mA"] = _float(row.get("sfp_current_mA", 30.0)) * \
                (1.0 + random.uniform(-0.2, 0.3) * severity)
            if j >= 2:
                row["sfp_rx_degraded_3poll"] = 1.0
            # Growing CRC errors as signal deteriorates
            row["intf_ctr_crc_fcs_delta"] = random.uniform(0, 500) * severity
            row["intf_ctr_input_errors_delta"] = random.uniform(0, 200) * severity
            row["intf_error_rate_5m"] = sum(
                r.get("intf_ctr_crc_fcs_delta", 0.0)
                + r.get("intf_ctr_input_errors_delta", 0.0)
                for r in block[:j + 1])
            row["sfp_tx_fault_count"] = int(random.uniform(0, 5) * severity)
            row["label_sfp_degraded"] = 1
            row["label_link_errors"] = 1 if severity > 0.7 else 0
            row["target"] = 1
            row["source"] = "synth_sfp_degraded"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                if not m.startswith("sfp_") and not m.startswith("intf_ctr")],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 13: FC2 Drops  (Sheet1 R69-R72) ─────────────────────────────
    # FC2-layer drop storm: TX/RX drops, bad-frames, port errors.
    # Can be caused by slow-drain, oversubscription, or credit exhaustion.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.4, shape=shape)
            row["fc2_total_txdrop_delta"] = random.uniform(50, 5000) * severity
            row["fc2_total_rxdrop_delta"] = random.uniform(30, 3000) * severity
            row["fc2_total_txerr_delta"] = random.uniform(10, 1000) * severity
            row["fc2_very_bad_frames_rx_delta"] = random.uniform(0, 100) * severity
            row["fc2_drop_total_txdrop_delta"] = row["fc2_total_txdrop_delta"]
            row["fc2_drop_total_rxdrop_delta"] = row["fc2_total_rxdrop_delta"]
            row["fc2_drop_total_txerr_delta"] = row["fc2_total_txerr_delta"]
            # Port state degrades: some ports go down under drop storm
            base_up = _float(row.get("fc2_port_up", 4.0))
            ports_down = int(max(1, base_up * severity * 0.4))
            row["fc2_port_down"] = _float(row.get("fc2_port_down", 0.0)) + ports_down
            row["fc2_port_up"] = max(0.0, base_up - ports_down)
            # FLOGI entries may drop as ports go down
            row["fc2_flogi_entry_count"] = max(0.0,
                _float(row.get("fc2_flogi_entry_count", 0.0)) - ports_down)
            row["fc2_drop_rate_5m"] = sum(
                r.get("fc2_total_txdrop_delta", 0.0)
                + r.get("fc2_total_rxdrop_delta", 0.0)
                + r.get("fc2_total_txerr_delta", 0.0)
                for r in block[:j + 1])
            # BB credit exhaustion — reduce FROM the cloned real value, don't set absolute 32
            row["intf_bb_tx_remaining"] = max(0.0,
                _float(row.get("intf_bb_tx_remaining", 4.0)) * (1 - 0.8 * severity))
            row["intf_bb_rx_remaining"] = max(0.0,
                _float(row.get("intf_bb_rx_remaining", 4.0)) * (1 - 0.5 * severity))
            # Correlated log events
            row["log_fc2_events"] = random.uniform(5, 40) * severity
            row["log_severity_3_error"] = _float(row.get("log_severity_3_error", 0.0)) + \
                random.uniform(2, 20) * severity
            row["label_fc2_drops"] = 1
            row["target"] = 1
            row["source"] = "synth_fc2_drops"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                if not m.startswith("fc2_") and not m.startswith("intf_bb")],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 14: Port Flap  (Sheet1 R55-R58) ─────────────────────────────
    # Ports cycling up/down: status_init count rises, sfpAbsent spikes,
    # error_state_count increases. Syslog link events spike.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        base_up = stats.get("intf_brief_up_ports", (4.0, 1.0))[0]
        base_total = stats.get("intf_brief_total_ports", (16.0, 1.0))[0]
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            flapping = int(max(1, base_up * severity * 0.5))
            row["intf_brief_status_init"] = flapping
            row["intf_brief_error_state_count"] = flapping
            row["intf_brief_status_down"] = int(base_up * severity * 0.3)
            row["intf_brief_up_ports"] = max(0, int(base_up) - flapping)
            row["intf_brief_used_port_count"] = row["intf_brief_up_ports"]
            row["intf_brief_port_utilization_pct"] = (
                100.0 * row["intf_brief_up_ports"] / max(1, base_total))
            row["log_link_events"] = int(flapping * random.uniform(10, 30))
            row["log_total_lines"] = 500
            row["log_error_burst_5m"] = row["log_link_events"] * 1.5
            row["intf_ctr_link_failures_delta"] = random.uniform(5, 50) * severity
            row["link_flap_rate_5m"] = sum(
                r.get("intf_ctr_link_failures_delta", 0.0) for r in block[:j + 1])
            row["label_port_flap"] = 1
            row["label_link_errors"] = 1 if severity > 0.6 else 0
            row["target"] = 1
            row["source"] = "synth_port_flap"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                if not m.startswith("intf_brief_") and not m.startswith("log_")],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 15: Environment Thermal  (show environment temperature) ─────
    # Over-temperature event: sensors approach minor/major thresholds,
    # margin shrinks, sensor count may drop (failed sensor).
    # Severe thermal events cause SMA alarms and log severity spikes.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.3, shape=shape)
            # Temperatures rise toward thresholds
            row["env_inlet_temp_max"] = 30 + random.uniform(10, 25) * severity
            row["env_outlet_temp_max"] = 35 + random.uniform(15, 35) * severity
            row["env_asic_temp_max"] = 50 + random.uniform(10, 30) * severity
            row["env_cpu_temp"] = 45 + random.uniform(10, 25) * severity
            # Margin to minor threshold shrinks (normal ~20°C, alarm <5°C)
            row["env_temp_minor_margin_min"] = max(0, int(20 - 18 * severity))
            # Sensor may fail in severe cases
            base_sensors = _float(row.get("env_sensor_count", 8.0))
            if severity > 0.7 and random.random() < 0.3:
                row["env_sensor_ok_count"] = max(0.0, base_sensors - random.randint(1, 2))
            else:
                row["env_sensor_ok_count"] = base_sensors
            row["env_sensor_count"] = base_sensors
            # Fan degradation may accompany thermal events
            if random.random() < 0.4 * severity:
                row["env_fan_ok"] = max(0.0, _float(row.get("env_fan_ok", 4.0)) - 1)
                row["env_fan_all_ok"] = 0.0
            # SMA alarm spikes from thermal threshold crossing
            row["sma_alarm_events"] = _float(row.get("sma_alarm_events", 0.0)) + \
                random.uniform(5, 40) * severity
            row["sma_total_events"] = _float(row.get("sma_total_events", 0.0)) + \
                row["sma_alarm_events"]
            # Log severity spikes
            row["log_severity_2_critical"] = _float(row.get("log_severity_2_critical", 0.0)) + \
                random.uniform(1, 8) * severity
            row["log_severity_3_error"] = _float(row.get("log_severity_3_error", 0.0)) + \
                random.uniform(2, 15) * severity
            row["label_env_thermal"] = 1
            row["target"] = 1
            row["source"] = "synth_env_thermal"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                if not m.startswith("env_") and not m.startswith("sma_")
                                and not m.startswith("log_")],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # ── Mode 16: Environment Power  (show environment power) ─────────────
    # PSU failure / redundancy loss: PSU drops off, available power
    # shrinks, redundancy mode lost.  May cascade to port shutdowns
    # and SMA alarms.
    for _ in range(n_per_mode):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        shape = random.choice(SEVERITY_SHAPES)
        for j, row in enumerate(block):
            severity = _severity_ramp(j, len(block), base=0.4, shape=shape)
            # PSU fails
            base_psu = _float(row.get("env_psu_total", 2.0))
            failed = 1 if severity > 0.3 else 0
            row["env_psu_total"] = base_psu
            row["env_psu_ok"] = max(0.0, base_psu - failed)
            row["env_psu_absent"] = 0.0
            # Power budget shrinks
            cap = _float(row.get("env_power_capacity_w", 1500.0))
            row["env_power_capacity_w"] = cap * (1.0 - 0.5 * severity * failed)
            row["env_power_allocated_w"] = _float(row.get("env_power_allocated_w", 800.0))
            row["env_power_available_w"] = max(0.0,
                row["env_power_capacity_w"] - row["env_power_allocated_w"])
            # Redundancy lost
            row["env_power_redundancy_ok"] = 0.0 if failed else 1.0
            # Ports may go down if power insufficient
            if severity > 0.6 and random.random() < 0.5:
                base_up = _float(row.get("intf_brief_up_ports", 8.0))
                ports_lost = int(max(1, base_up * 0.3 * severity))
                row["intf_brief_up_ports"] = max(0.0, base_up - ports_lost)
                row["intf_brief_status_down"] = _float(row.get("intf_brief_status_down", 0.0)) + ports_lost
            # SMA alarm from power event
            row["sma_alarm_events"] = _float(row.get("sma_alarm_events", 0.0)) + \
                random.uniform(3, 20) * severity
            row["sma_total_events"] = _float(row.get("sma_total_events", 0.0)) + \
                row["sma_alarm_events"]
            # Log events
            row["log_severity_1_alert"] = _float(row.get("log_severity_1_alert", 0.0)) + \
                random.uniform(1, 5) * severity
            row["log_severity_2_critical"] = _float(row.get("log_severity_2_critical", 0.0)) + \
                random.uniform(1, 8) * severity
            row["label_env_power"] = 1
            row["target"] = 1
            row["source"] = "synth_env_power"
            _inject_noise(row, [m for m in GAUGE_FEATURES
                                if not m.startswith("env_") and not m.startswith("sma_")
                                and not m.startswith("log_") and not m.startswith("intf_brief_")],
                          stats, scale=0.15)
        synth_rows.extend(block)

    # Fill missing label columns in synthetic rows
    for row in synth_rows:
        for lbl in SUB_LABELS:
            if lbl not in row:
                row[lbl] = 0

    # ── Hard Negatives: synthetic HEALTHY rows with low-level protocol activity ────
    # The real healthy rows all have zero rolling/delta features because the
    # captures came from idle switches (no FSPF events, no RSCN, no zone merges).
    # Without hard negatives, the RF learns trivially: rolling==0 → healthy.
    # We generate hard negatives by cloning real blocks and injecting LOW-LEVEL
    # (sub-threshold) activity in the same channels as each failure mode, but
    # at severity 0.05–0.15 (well below failure detection threshold).
    # These rows have target=0 and source='synth_healthy_noise'.
    n_hard_neg = n_per_mode  # same count as one failure mode (~80 rows)
    HARD_NEG_CHANNELS = [
        # (feature_cols, scale, max_val)  – small random bumps per channel group
        (["fspf_spf_computations_delta", "fspf_tx_retransmitted_lsu_delta",
          "fspf_nbr_state_transitions_delta", "fspf_lsdb_change_count_delta"],
         0.5, 3.0),
        (["rscn_sw_rscn_sent_delta", "rscn_rscn_sent_delta",
          "rscn_sw_rscn_acc_sent_delta", "rscn_rscn_acc_sent_delta"],
         0.3, 5.0),
        (["fcns_deregistration_requests_received_delta",
          "fcns_reject_responses_sent_delta"],
         0.3, 2.0),
        (["zone_merge_requests_recvd_delta", "zone_merge_requests_sent_delta",
          "zone_change_rejects_recvd_delta"],
         0.3, 2.0),
        (["fcdomain_disruptive_reconfigs_delta",
          "fcdomain_principal_switch_selections_delta"],
         0.2, 1.0),
        (["intf_ctr_crc_fcs_delta", "intf_ctr_input_errors_delta",
          "intf_ctr_link_failures_delta", "intf_ctr_sync_losses_delta"],
         0.4, 5.0),
        (["fc2_total_txdrop_delta", "fc2_total_rxdrop_delta"],
         0.3, 20.0),
    ]
    for _ in range(n_hard_neg):
        host = random.choice(hosts)
        stats = _get_host_stats(rows, host)
        block = _clone_block(host)
        # Pick 1-2 random channel groups to inject low-level activity
        chosen = random.sample(HARD_NEG_CHANNELS,
                               k=random.randint(1, 2))
        for j, row in enumerate(block):
            # Low severity: 0.05–0.15 — well below failure thresholds
            low_sev = random.uniform(0.05, 0.15)
            for feat_list, scale, cap in chosen:
                for f in feat_list:
                    bump = random.uniform(0, scale) * low_sev
                    row[f] = min(cap, _float(row.get(f, 0.0)) + bump)
            # Recompute rolling features for this block inline
            row["fspf_spf_rate_5m"] = sum(
                r.get("fspf_spf_computations_delta", 0.0) for r in block[:j + 1])
            row["fspf_error_rate_5m"] = sum(
                r.get("fspf_tx_retransmitted_lsu_delta", 0.0)
                + r.get("fspf_rx_error_packets_delta", 0.0) for r in block[:j + 1])
            row["rscn_total_sent_rate_5m"] = sum(
                r.get("rscn_sw_rscn_sent_delta", 0.0)
                + r.get("rscn_rscn_sent_delta", 0.0) for r in block[:j + 1])
            row["fcns_reject_rate_5m"] = sum(
                r.get("fcns_reject_responses_sent_delta", 0.0) for r in block[:j + 1])
            row["zone_merge_activity_5m"] = sum(
                r.get("zone_merge_requests_recvd_delta", 0.0)
                + r.get("zone_merge_requests_sent_delta", 0.0) for r in block[:j + 1])
            row["intf_error_rate_5m"] = sum(
                r.get("intf_ctr_crc_fcs_delta", 0.0)
                + r.get("intf_ctr_input_errors_delta", 0.0)
                + r.get("intf_ctr_link_failures_delta", 0.0) for r in block[:j + 1])
            row["fc2_drop_rate_5m"] = sum(
                r.get("fc2_total_txdrop_delta", 0.0)
                + r.get("fc2_total_rxdrop_delta", 0.0) for r in block[:j + 1])
            row["fcns_dereg_rate_5m"] = sum(
                r.get("fcns_deregistration_requests_received_delta", 0.0)
                for r in block[:j + 1])
            row["fcdomain_instability_5m"] = sum(
                r.get("fcdomain_disruptive_reconfigs_delta", 0.0)
                + r.get("fcdomain_principal_switch_selections_delta", 0.0)
                for r in block[:j + 1])
            # Keep target=0 (healthy), mark source
            for lbl in SUB_LABELS:
                row[lbl] = 0
            row["target"] = 0
            row["source"] = "synth_healthy_noise"
            _inject_noise(row, GAUGE_FEATURES, stats, scale=0.05)
        synth_rows.extend(block)

    # ── Cross-mode contamination ─────────────────────────────────────────
    # 12% of unhealthy blocks get a mild secondary signal from a different
    # failure mode.  Forces the model to handle real-world partial-overlap
    # events (e.g. RSCN storm that also triggers FSPF re-computation) and
    # prevents over-specialised per-mode decision boundaries.
    CONTAM_CHANNELS = [
        (["fspf_spf_computations_delta", "fspf_error_rate_5m"],             0.05, 4.0),
        (["rscn_sw_rscn_sent_delta", "rscn_total_sent_rate_5m"],            0.05, 8.0),
        (["intf_ctr_crc_fcs_delta", "intf_error_rate_5m"],                  0.05, 4.0),
        (["fc2_total_txdrop_delta", "fc2_drop_rate_5m"],                    0.05, 15.0),
        (["log_severity_3_error", "log_severity_4_warning"],                0.05, 6.0),
        (["flogi_change_3poll", "flogi_churn_rate_5m"],                     0.04, 5.0),
        (["fcdomain_disruptive_reconfigs_delta", "fcdomain_instability_5m"], 0.04, 2.0),
    ]
    n_contaminated = 0
    for row in synth_rows:
        if row.get("target", 0) == 1 and random.random() < 0.12:
            ch = random.choice(CONTAM_CHANNELS)
            feat_list, scale, cap = ch
            for f in feat_list:
                bump = random.uniform(0, scale) * random.uniform(0.5, 1.5)
                row[f] = min(cap, _float(row.get(f, 0.0)) + bump)
            n_contaminated += 1

    print("[synth] Generated %d synthetic unhealthy rows across 16 failure modes" %
          (len(synth_rows) - n_hard_neg * len(block)), file=sys.stderr)
    print("[synth] Generated %d hard-negative healthy rows (low-level protocol noise)" %
          (n_hard_neg * len(block)), file=sys.stderr)
    print("[synth] Applied cross-mode contamination to %d unhealthy rows (12%% rate)" %
          n_contaminated, file=sys.stderr)
    return synth_rows


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 7:  Select final feature columns + write CSV
# ─────────────────────────────────────────────────────────────────────────────

def _select_training_features():
    """Return the ordered list of feature columns for the training CSV."""
    # We keep gauge features, delta features, rolling features, config features
    # But drop raw counter values (only deltas are meaningful for training)
    # Also drop fspf_local_domain_id (identifier, not signal)
    cols = (
        ["ts", "host"]
        + GAUGE_FEATURES
        + DELTA_FEATURES
        + ROLLING_FEATURES
        + CONFIG_FEATURES
        + SUB_LABELS
        + ["target", "source"]
    )
    return cols


def _write_csv(rows, path, columns):
    """Write rows to CSV, filling missing columns with 0."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = {}
            for c in columns:
                v = row.get(c, 0)
                if isinstance(v, float):
                    out[c] = round(v, 6)
                else:
                    out[c] = v
            w.writerow(out)
    print("[write] %d rows × %d cols → %s" % (len(rows), len(columns), path),
          file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
#  Summary / diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(all_rows, columns):
    n_real = sum(1 for r in all_rows if r.get("source") == "real")
    n_synth = sum(1 for r in all_rows if r.get("source", "").startswith("synth"))
    n_target = sum(1 for r in all_rows if r.get("target", 0) == 1)
    hosts = sorted(set(r["host"] for r in all_rows))

    print("\n" + "=" * 72)
    print("PROTOCOL TRAINING DATA SUMMARY")
    print("=" * 72)
    print("  Total rows       : %d" % len(all_rows))
    print("  Real (healthy)   : %d" % n_real)
    print("  Synthetic (unhl) : %d" % n_synth)
    print("  Target=1 ratio   : %.1f%%" % (100.0 * n_target / max(1, len(all_rows))))
    print("  Hosts            : %s" % ", ".join(hosts))
    print("  Feature columns  : %d" % (len(columns) - 4))  # minus ts, host, target, source
    print()

    # Feature groups
    print("  Feature groups:")
    print("    Gauge features       : %d" % len(GAUGE_FEATURES))
    print("    Delta features       : %d" % len(DELTA_FEATURES))
    print("    Rolling features     : %d" % len(ROLLING_FEATURES))
    print("    Config features      : %d" % len(CONFIG_FEATURES))
    print("    Sub-labels           : %d" % len(SUB_LABELS))
    print("    TOTAL trainable feat : %d" % (
        len(GAUGE_FEATURES) + len(DELTA_FEATURES) + len(ROLLING_FEATURES) + len(CONFIG_FEATURES)))
    print()

    # Per-host stats
    print("  Per-host row counts:")
    for host in hosts:
        nr = sum(1 for r in all_rows if r["host"] == host and r.get("source") == "real")
        ns = sum(1 for r in all_rows if r["host"] == host and r.get("source", "").startswith("synth"))
        print("    %s : %d real + %d synth = %d total" % (host, nr, ns, nr + ns))
    print()

    # Synthetic breakdown
    print("  Synthetic breakdown by failure mode:")
    from collections import Counter
    mode_counts = Counter(r.get("source", "") for r in all_rows if r.get("source", "").startswith("synth"))
    for mode, cnt in sorted(mode_counts.items()):
        print("    %-35s : %4d rows" % (mode, cnt))
    print()

    # Protocol health weight recommendation
    print("  Protocol health weight in overall switch score:")
    print("    Recommended : 0.10  (same tier as system_resources)")
    print("    Rationale   : Control-plane stability is a supporting signal,")
    print("                  less directly actionable than port-level congestion")
    print("                  but critical for overall fabric health.")
    print("    NOTE        : Final weight should be tuned via stacking meta-learner")
    print("                  once incident labels exist.")
    print("=" * 72)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Prepare protocol training CSV (flatten + features + synthetic data)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--in-dir", default="/ws/juriti-bgl/proto_live",
                    help="Directory containing protocol_metrics.csv and protocol_config.csv")
    ap.add_argument("--out", default=None,
                    help="Output CSV path (default: <in-dir>/protocol_training.csv)")
    ap.add_argument("--synth-frac", type=float, default=0.15,
                    help="Fraction of synthetic unhealthy rows to inject (0.0 to disable)")
    ap.add_argument("--cadence", type=int, default=120,
                    help="Dynamic poll cadence in seconds (for rolling window calculation)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for synthetic data generation")
    args = ap.parse_args()

    metrics_path = os.path.join(args.in_dir, "protocol_metrics.csv")
    config_path = os.path.join(args.in_dir, "protocol_config.csv")
    out_path = args.out or os.path.join(args.in_dir, "protocol_training.csv")

    if not os.path.exists(metrics_path):
        sys.exit("ERROR: %s not found" % metrics_path)
    if not os.path.exists(config_path):
        sys.exit("ERROR: %s not found" % config_path)

    # ── Stage 1: Read + aggregate ────────────────────────────────────────
    print("[stage 1] Reading long CSVs ...", file=sys.stderr)
    dyn_rows = _read_long_csv(metrics_path)
    cfg_rows = _read_long_csv(config_path)
    print("  protocol_metrics : %d long rows" % len(dyn_rows), file=sys.stderr)
    print("  protocol_config  : %d long rows" % len(cfg_rows), file=sys.stderr)

    print("[stage 1] Aggregating across VSANs → host level ...", file=sys.stderr)
    dyn_agg = _aggregate_to_host_level(dyn_rows)
    cfg_agg = _aggregate_to_host_level(cfg_rows)
    print("  dynamic snapshots : %d (ts, host) pairs" % len(dyn_agg), file=sys.stderr)
    print("  config  snapshots : %d (ts, host) pairs" % len(cfg_agg), file=sys.stderr)

    # Discover all metric names that actually appeared
    all_dyn_metrics = set()
    for vals in dyn_agg.values():
        all_dyn_metrics.update(vals.keys())
    all_cfg_metrics = set()
    for vals in cfg_agg.values():
        all_cfg_metrics.update(vals.keys())

    # Filter to known features (ignore fspf_local_domain_id, fcdomain_current_domain_id)
    known_dyn = set(GAUGE_FEATURES + COUNTER_METRICS)
    all_dyn_final = sorted(all_dyn_metrics & known_dyn)
    known_cfg = set(CONFIG_FEATURES)
    all_cfg_final = sorted(all_cfg_metrics & known_cfg)

    print("  dynamic metrics kept  : %d" % len(all_dyn_final), file=sys.stderr)
    print("  config  metrics kept  : %d" % len(all_cfg_final), file=sys.stderr)

    # ── Stage 2: Pivot + merge config ────────────────────────────────────
    print("[stage 2] Pivoting to wide format + forward-filling config ...",
          file=sys.stderr)
    wide_rows = _build_wide_df(dyn_agg, cfg_agg, all_dyn_final, all_cfg_final)
    print("  wide rows : %d" % len(wide_rows), file=sys.stderr)

    # ── Stage 3: Compute deltas ──────────────────────────────────────────
    print("[stage 3] Computing counter deltas ...", file=sys.stderr)
    wide_rows = _compute_deltas(wide_rows)

    # ── Stage 4: Rolling / derived features ──────────────────────────────
    print("[stage 4] Computing rolling features (5-min window) ...", file=sys.stderr)
    wide_rows = _compute_rolling(wide_rows, cadence_sec=args.cadence)

    # ── Stage 5: Label real data ─────────────────────────────────────────
    print("[stage 5] Labeling real data (all healthy) ...", file=sys.stderr)
    wide_rows = _label_real(wide_rows)

    # ── Stage 6: Synthetic unhealthy data ────────────────────────────────
    if args.synth_frac > 0:
        print("[stage 6] Generating synthetic unhealthy data (frac=%.2f) ..." %
              args.synth_frac, file=sys.stderr)
        synth = _generate_synthetic(wide_rows, frac=args.synth_frac, seed=args.seed)
        all_rows = wide_rows + synth
    else:
        print("[stage 6] Skipped (synth_frac=0)", file=sys.stderr)
        all_rows = wide_rows

    # Sort by (host, ts)
    all_rows.sort(key=lambda r: (r["host"], r["ts"]))

    # ── Stage 7: Write output ────────────────────────────────────────────
    columns = _select_training_features()
    _write_csv(all_rows, out_path, columns)

    # ── Summary ──────────────────────────────────────────────────────────
    _print_summary(all_rows, columns)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
