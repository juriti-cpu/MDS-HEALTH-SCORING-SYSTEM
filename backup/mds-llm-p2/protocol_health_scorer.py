#!/usr/bin/env python3
"""
protocol_health_scorer.py
─────────────────────────
LIVE scoring engine for MDS protocol health.

Loads the trained protocol_health_model.pkl, maintains a per-host rolling
window of protocol metrics, and produces a calibrated health score
(0.0–1.0) after every protocol poll cycle.

    health_score = 1 - P(abnormal | z_features)

This module is designed to be:
  1) Imported by mds_unified_sampler.py  / mds_protocol_sampler.py
     as a callback after each protocol data collection cycle.
  2) Run standalone against a SQLite or CSV data source for batch scoring.

The scorer mirrors the exact feature engineering in
prepare_protocol_training.py (VSAN aggregation → deltas → rolling → z-score)
so that training and inference are perfectly aligned.

Normalization:
  Rolling per-host z-score  (config: norm_window_polls=60, min_polls=10).
  When a host has fewer than min_polls readings, falls back to fleet-wide
  stats stored in the config JSON.

Dependencies  (runtime):
  - pickle, json, csv, math, collections  (stdlib only)
  - numpy (optional — pure-Python fallback if unavailable)

Usage as callback:
    from protocol_health_scorer import ProtocolHealthScorer

    scorer = ProtocolHealthScorer(
        model_path="exported_models/protocol_health_model.pkl",
        config_path="exported_models/switch_health_score_config.json",
    )

    # After each protocol poll cycle:
    score = scorer.ingest_and_score(host, ts, vsan_metrics, config_metrics)
    # score = {"health_score": 0.95, "risk_probability": 0.05, ...}

Usage standalone:
    python3 protocol_health_scorer.py \\
        --db /tmp/mds_unified.db \\
        --model exported_models/protocol_health_model.pkl \\
        --config exported_models/switch_health_score_config.json
"""
from __future__ import print_function

import json
import math
import os
import pickle
import sys
from collections import defaultdict, deque
from copy import deepcopy
from datetime import datetime

# ── Feature lists (imported from prepare module) ─────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from prepare_protocol_training import (
    GAUGE_FEATURES,
    COUNTER_METRICS,
    DELTA_FEATURES,
    ROLLING_FEATURES,
    CONFIG_FEATURES,
    _GLOBAL_METRICS,
    _AGG_MIN,
    _AGG_MAX,
)

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

# ── Import _CalibratedModel so pickle can deserialise the .pkl ────────────
# The model was pickled with _CalibratedModel from train_protocol_health.py.
# We re-define it here so the scorer module is self-contained.
try:
    from train_protocol_health import _CalibratedModel  # noqa: F401
except ImportError:
    # Self-contained fallback definition
    class _CalibratedModel(object):
        """Wraps raw LR + isotonic calibrator into a single predict_proba."""
        def __init__(self, clf, iso):
            self.clf = clf
            self.iso = iso
        def predict_proba(self, X):
            raw = self.clf.predict_proba(X)[:, 1]
            cal = self.iso.predict(raw)
            if _HAS_NUMPY:
                return np.column_stack([1.0 - cal, cal])
            else:
                return [[1.0 - c, c] for c in cal]
        @property
        def coef_(self):
            return self.clf.coef_
        @property
        def intercept_(self):
            return self.clf.intercept_


# ─────────────────────────────────────────────────────────────────────────────
#  ProtocolHealthScorer — the live scoring engine
# ─────────────────────────────────────────────────────────────────────────────

class ProtocolHealthScorer(object):
    """
    Stateful per-host protocol health scorer.

    Maintains a rolling window of wide-format snapshots per host and
    produces a calibrated health score after each poll.

    Thread safety: one instance per host, or use external locking.
    """

    def __init__(self, model_path=None, config_path=None,
                 norm_window=60, min_polls=10, cadence_sec=120):
        """
        Args:
            model_path:  Path to protocol_health_model.pkl
            config_path: Path to switch_health_score_config.json
            norm_window: Number of polls for rolling z-score window
            min_polls:   Minimum polls before using per-host stats
            cadence_sec: Expected poll cadence (for rolling feature window)
        """
        self._model = None
        self._z_cols = []
        self._feature_cols = []
        self._fallback_params = {}
        self._norm_window = norm_window
        self._min_polls = min_polls
        self._cadence_sec = cadence_sec

        # Per-host state: rolling window of wide-format snapshots
        self._host_history = defaultdict(lambda: deque(maxlen=norm_window))
        # Per-host last config snapshot (forward-filled)
        self._host_config = defaultdict(dict)
        # Per-host previous raw counters (for delta computation)
        self._host_prev_counters = {}

        # Load model + config
        if model_path:
            self._load_model(model_path)
        if config_path:
            self._load_config(config_path)

    def _load_model(self, path):
        """Load the trained .pkl model."""
        if not os.path.exists(path):
            print("[scorer] WARNING: model not found: %s" % path, file=sys.stderr)
            return

        # The model was pickled when train_protocol_health.py was run as
        # __main__, so the _CalibratedModel class is stored under __main__.
        # We patch sys.modules so pickle can find it.
        import importlib
        _original_main = sys.modules.get("__main__")
        try:
            # Try to import train_protocol_health first
            try:
                _train_mod = importlib.import_module("train_protocol_health")
            except ImportError:
                _train_mod = None

            if _train_mod and hasattr(_train_mod, "_CalibratedModel"):
                # Temporarily set __main__ to the training module so pickle
                # resolves __main__._CalibratedModel properly
                sys.modules["__main__"] = _train_mod

            with open(path, "rb") as f:
                bundle = pickle.load(f)
        finally:
            # Restore __main__
            if _original_main is not None:
                sys.modules["__main__"] = _original_main

        self._model = bundle["model"]
        self._z_cols = bundle["z_cols"]
        self._feature_cols = bundle["feature_cols"]
        print("[scorer] Loaded model with %d features from %s" % (
            len(self._feature_cols), path), file=sys.stderr)

    def _load_config(self, path):
        """Load fallback normalization params from config JSON."""
        if not os.path.exists(path):
            return
        with open(path) as f:
            cfg = json.load(f)
        ph = cfg.get("components", {}).get("protocol_health", {})
        ml = ph.get("ml_model", {})
        self._fallback_params = ml.get("fallback_norm_params", {})

        # Override from config if present
        norm = ml.get("normalization", {})
        if norm.get("norm_window_polls"):
            self._norm_window = norm["norm_window_polls"]
        if norm.get("min_polls_required"):
            self._min_polls = norm["min_polls_required"]

        print("[scorer] Loaded config: %d fallback params, window=%d, min_polls=%d" % (
            len(self._fallback_params), self._norm_window, self._min_polls),
            file=sys.stderr)

    # ─────────────────────────────────────────────────────────────────────
    #  VSAN aggregation  (long-format → host-level wide dict)
    # ─────────────────────────────────────────────────────────────────────

    def _aggregate_vsan_metrics(self, vsan_metrics):
        """
        Aggregate per-VSAN metric dict → single host-level dict.

        vsan_metrics: {vsan_id: {metric_name: value, ...}, ...}
        Returns:      {metric_name: aggregated_value, ...}
        """
        host_agg = {}

        for vsan_id, metrics in vsan_metrics.items():
            for metric, value in metrics.items():
                try:
                    val = float(value)
                except (ValueError, TypeError):
                    continue

                vsan = int(vsan_id) if vsan_id is not None else 0

                # Global metrics: only take vsan=0
                if metric in _GLOBAL_METRICS:
                    if vsan == 0:
                        host_agg[metric] = val
                    continue

                # Per-VSAN: skip vsan=0 for non-global
                if vsan == 0:
                    continue

                # Aggregate
                if metric in _AGG_MIN:
                    if metric not in host_agg:
                        host_agg[metric] = val
                    else:
                        host_agg[metric] = min(host_agg[metric], val)
                elif metric in _AGG_MAX:
                    if metric not in host_agg:
                        host_agg[metric] = val
                    else:
                        host_agg[metric] = max(host_agg[metric], val)
                else:
                    # Default: SUM
                    host_agg[metric] = host_agg.get(metric, 0.0) + val

        return host_agg

    # ─────────────────────────────────────────────────────────────────────
    #  Delta computation  (counter deltas, clamped to >= 0)
    # ─────────────────────────────────────────────────────────────────────

    def _compute_deltas(self, host, snapshot):
        """
        Compute counter deltas vs. previous snapshot.
        Mutates snapshot in-place (adds _delta columns).
        """
        prev = self._host_prev_counters.get(host)
        for cm in COUNTER_METRICS:
            delta_col = cm + "_delta"
            cur = snapshot.get(cm, 0.0)
            if prev is not None:
                d = cur - prev.get(cm, 0.0)
                snapshot[delta_col] = max(0.0, d)  # clamp counter resets
            else:
                snapshot[delta_col] = 0.0

        # Store current counters for next delta
        self._host_prev_counters[host] = {
            cm: snapshot.get(cm, 0.0) for cm in COUNTER_METRICS
        }

    # ─────────────────────────────────────────────────────────────────────
    #  Rolling / derived features  (5-min window)
    # ─────────────────────────────────────────────────────────────────────

    def _compute_rolling(self, host, snapshot):
        """
        Compute rolling features using the host's history window.
        Mutates snapshot in-place.
        """
        history = self._host_history[host]

        # Window: 5 min / cadence (at least 2 polls)
        win_size = max(2, int(300 / self._cadence_sec))
        win = list(history)[-win_size:]  # last N snapshots (not including current)
        win.append(snapshot)  # include current

        # fspf_spf_rate_5m
        snapshot["fspf_spf_rate_5m"] = sum(
            r.get("fspf_spf_computations_delta", 0.0) for r in win
        )

        # fspf_error_rate_5m
        snapshot["fspf_error_rate_5m"] = sum(
            r.get("fspf_rx_error_packets_delta", 0.0)
            + r.get("fspf_checksum_errors_delta", 0.0)
            + r.get("fspf_tx_retransmitted_lsu_delta", 0.0)
            for r in win
        )

        # rscn_total_sent_rate_5m
        snapshot["rscn_total_sent_rate_5m"] = sum(
            r.get("rscn_sw_rscn_sent_delta", 0.0)
            + r.get("rscn_rscn_sent_delta", 0.0)
            for r in win
        )

        # zone_reject_rate_5m
        snapshot["zone_reject_rate_5m"] = sum(
            r.get("zone_merge_rejects_recvd_delta", 0.0)
            + r.get("zone_merge_rejects_sent_delta", 0.0)
            + r.get("zone_change_rejects_recvd_delta", 0.0)
            + r.get("zone_change_rejects_sent_delta", 0.0)
            for r in win
        )

        # fcns_reject_rate_5m
        snapshot["fcns_reject_rate_5m"] = sum(
            r.get("fcns_reject_responses_sent_delta", 0.0) for r in win
        )

        # flogi_change_3poll
        lookback = min(3, len(history))
        if lookback > 0:
            snapshot["flogi_change_3poll"] = (
                snapshot.get("flogi_total", 0.0)
                - list(history)[-lookback].get("flogi_total", 0.0)
            )
        else:
            snapshot["flogi_change_3poll"] = 0.0

        # fspf_spf_sustained_3poll
        recent = list(history)[-2:] + [snapshot]  # last 3 polls
        snapshot["fspf_spf_sustained_3poll"] = 1.0 if (
            len(recent) >= 3
            and all(r.get("fspf_spf_computations_delta", 0.0) > 0 for r in recent)
        ) else 0.0

        # fcdomain_instability_5m
        snapshot["fcdomain_instability_5m"] = sum(
            r.get("fcdomain_disruptive_reconfigs_delta", 0.0)
            + r.get("fcdomain_principal_switch_selections_delta", 0.0)
            for r in win
        )

        # ── New derived features (Excel Sheet1) ─────────────────────────

        # flogi_churn_rate_5m
        first_flogi = win[0].get("flogi_total", 0.0) if win else 0.0
        snapshot["flogi_churn_rate_5m"] = abs(
            snapshot.get("flogi_total", 0.0) - first_flogi
        )

        # fcns_flogi_delta
        snapshot["fcns_flogi_delta"] = abs(
            snapshot.get("fcns_total_entries", 0.0)
            - snapshot.get("flogi_total", 0.0)
        )

        # fspf_adjacency_instability_5m
        snapshot["fspf_adjacency_instability_5m"] = sum(
            r.get("fspf_nbr_state_transitions_delta", 0.0) for r in win
        )

        # fspf_dead_interval_rate_5m
        snapshot["fspf_dead_interval_rate_5m"] = sum(
            r.get("fspf_dead_interval_expiry_delta", 0.0) for r in win
        )

        # fspf_lsdb_change_rate_5m
        snapshot["fspf_lsdb_change_rate_5m"] = sum(
            r.get("fspf_lsdb_change_count_delta", 0.0) for r in win
        )

        # fcns_dereg_rate_5m
        snapshot["fcns_dereg_rate_5m"] = sum(
            r.get("fcns_deregistration_requests_received_delta", 0.0)
            for r in win
        )

        # rscn_reject_rate_5m
        snapshot["rscn_reject_rate_5m"] = sum(
            r.get("rscn_sw_rscn_rjt_sent_delta", 0.0)
            + r.get("rscn_sw_rscn_rjt_received_delta", 0.0)
            + r.get("rscn_rscn_rjt_sent_delta", 0.0)
            + r.get("rscn_rscn_rjt_received_delta", 0.0)
            for r in win
        )

        # zone_merge_activity_5m
        snapshot["zone_merge_activity_5m"] = sum(
            r.get("zone_merge_requests_recvd_delta", 0.0)
            + r.get("zone_merge_requests_sent_delta", 0.0)
            + r.get("zone_merge_accepts_recvd_delta", 0.0)
            + r.get("zone_merge_accepts_sent_delta", 0.0)
            + r.get("zone_merge_rejects_recvd_delta", 0.0)
            + r.get("zone_merge_rejects_sent_delta", 0.0)
            for r in win
        )

        # intf_error_rate_5m — CRC + errors + zone drops + timeout + credit loss
        snapshot["intf_error_rate_5m"] = sum(
            r.get("intf_ctr_crc_fcs_delta", 0.0)
            + r.get("intf_ctr_input_errors_delta", 0.0)
            + r.get("intf_ctr_output_errors_delta", 0.0)
            + r.get("intf_ctr_zone_drops_delta", 0.0)
            + r.get("intf_ctr_timeout_discards_delta", 0.0)
            + r.get("intf_ctr_credit_loss_delta", 0.0)
            for r in win
        )

        # link_flap_rate_5m — link failures + sync losses + signal losses
        snapshot["link_flap_rate_5m"] = sum(
            r.get("intf_ctr_link_failures_delta", 0.0)
            + r.get("intf_ctr_sync_losses_delta", 0.0)
            + r.get("intf_ctr_signal_losses_delta", 0.0)
            for r in win
        )

        # fc2_drop_rate_5m — FC2-layer TX/RX drops + TX errors
        snapshot["fc2_drop_rate_5m"] = sum(
            r.get("fc2_total_txdrop_delta", 0.0)
            + r.get("fc2_total_rxdrop_delta", 0.0)
            + r.get("fc2_total_txerr_delta", 0.0)
            for r in win
        )

        # log_error_burst_5m — severity-3 (ERROR) log lines accumulated over window
        snapshot["log_error_burst_5m"] = sum(
            r.get("log_severity_3_error", 0.0) for r in win
        )

        # sfp_rx_degraded_3poll — 1 if Rx power dropped >2 dBm over last 3 polls
        hist_list = list(history)
        if len(hist_list) >= 2:
            sfp_old = hist_list[-2].get("sfp_rx_power_dBm", 0.0)
            sfp_now = snapshot.get("sfp_rx_power_dBm", 0.0)
            snapshot["sfp_rx_degraded_3poll"] = (
                1.0 if (sfp_old != 0.0 and (sfp_old - sfp_now) > 2.0) else 0.0
            )
        else:
            snapshot["sfp_rx_degraded_3poll"] = 0.0

    # ─────────────────────────────────────────────────────────────────────
    #  Per-host rolling z-score
    # ─────────────────────────────────────────────────────────────────────

    def _zscore(self, host, snapshot):
        """
        Z-score the feature columns.

        Strategy: use fleet-wide training stats (fallback_norm_params) as the
        PRIMARY normalization — this ensures the z-space matches what the model
        was trained on.  Per-host rolling stats are used ONLY for features
        where the host has accumulated enough history AND shows meaningful
        variance (std > 0.1), indicating the host has a different baseline.

        Returns: dict of {z_col_name: z_value}
        """
        history = self._host_history[host]
        z_values = {}

        have_host_stats = len(history) >= self._min_polls

        for feat_col in self._feature_cols:
            z_col = feat_col + "_z"
            val = snapshot.get(feat_col, 0.0)

            # Default: fleet-wide (training) stats
            fb = self._fallback_params.get(feat_col, {})
            mu = fb.get("mean", 0.0)
            sigma = fb.get("std", 1.0)

            # Override with per-host stats ONLY when:
            # 1) We have enough history
            # 2) The per-host std is meaningful (> 0.1)
            # This handles features where the host genuinely differs
            # from fleet average, without breaking z=0 semantics
            if have_host_stats:
                host_vals = [r.get(feat_col, 0.0) for r in history]
                n = len(host_vals)
                if n > 0:
                    host_mu = sum(host_vals) / n
                    host_var = sum((v - host_mu) ** 2 for v in host_vals) / n if n > 1 else 0.0
                    host_sigma = host_var ** 0.5
                    # Only use per-host if it shows real variance
                    if host_sigma > 0.1:
                        mu = host_mu
                        sigma = host_sigma

            if sigma < 1e-8:
                sigma = 1.0

            z_values[z_col] = (val - mu) / sigma

        return z_values

    # ─────────────────────────────────────────────────────────────────────
    #  Model inference
    # ─────────────────────────────────────────────────────────────────────

    def _predict(self, z_values):
        """
        Run the calibrated model on z-scored features.
        Returns P(abnormal).
        """
        if self._model is None:
            return 0.0  # No model → healthy by default

        # Build feature vector in correct order
        if _HAS_NUMPY:
            x = np.array([[z_values.get(z, 0.0) for z in self._z_cols]])
            prob = self._model.predict_proba(x)[0, 1]
        else:
            # Pure-Python fallback (no numpy): use raw LR coefficients
            # This works for the uncalibrated model path
            x = [z_values.get(z, 0.0) for z in self._z_cols]
            coef = self._model.clf.coef_[0] if hasattr(self._model, 'clf') \
                else self._model.coef_[0]
            intercept = self._model.clf.intercept_[0] if hasattr(self._model, 'clf') \
                else self._model.intercept_[0]
            logit = sum(c * v for c, v in zip(coef, x)) + intercept
            raw_prob = 1.0 / (1.0 + math.exp(-logit))

            # Apply isotonic calibration if available
            if hasattr(self._model, 'iso'):
                try:
                    import numpy as _np
                    prob = self._model.iso.predict(
                        _np.array([raw_prob]))[0]
                except (ImportError, Exception):
                    prob = raw_prob
            else:
                prob = raw_prob

        return float(prob)

    # ─────────────────────────────────────────────────────────────────────
    #  Main entry point: ingest a poll + produce score
    # ─────────────────────────────────────────────────────────────────────

    def ingest_and_score(self, host, ts, vsan_metrics, config_metrics=None):
        """
        Process one protocol poll cycle and return a health score.

        Args:
            host:           Switch IP / hostname
            ts:             ISO timestamp string
            vsan_metrics:   {vsan_id: {metric: value, ...}, ...}
                            Dynamic protocol metrics from this poll
            config_metrics: {vsan_id: {metric: value, ...}, ...}
                            Config metrics (optional — forward-filled from last)

        Returns: dict {
            "host":             str,
            "ts":               str,
            "health_score":     float (0.0–1.0, higher=healthier),
            "risk_probability": float (0.0–1.0, P(abnormal)),
            "polls_collected":  int,
            "using_fleet_norm": bool,
            "top_risk_features": list of (feature, z_value) tuples,
        }
        """
        # 1. Update config (forward-fill)
        if config_metrics:
            cfg_agg = self._aggregate_vsan_metrics(config_metrics)
            self._host_config[host].update(cfg_agg)

        # 2. Aggregate dynamic VSAN metrics → host level
        snapshot = self._aggregate_vsan_metrics(vsan_metrics)

        # 3. Merge forward-filled config
        for k, v in self._host_config[host].items():
            if k not in snapshot:
                snapshot[k] = v

        # 4. Compute counter deltas
        self._compute_deltas(host, snapshot)

        # 5. Compute rolling / derived features
        self._compute_rolling(host, snapshot)

        # 6. Z-score
        z_values = self._zscore(host, snapshot)

        # 7. Store in history (AFTER z-score so z-score uses prior history)
        snapshot["ts"] = ts
        self._host_history[host].append(snapshot)

        # 8. Predict
        risk_prob = self._predict(z_values)
        health_score = round(1.0 - risk_prob, 4)

        # 9. Top risk features (highest positive z-values on risk features)
        top_risk = []
        if self._model is not None and hasattr(self._model, 'clf'):
            coef = self._model.clf.coef_[0] if hasattr(self._model, 'clf') \
                else self._model.coef_[0]
            feat_risk = []
            for i, z_col in enumerate(self._z_cols):
                zv = z_values.get(z_col, 0.0)
                contribution = coef[i] * zv  # signed contribution to logit
                if contribution > 0.1:  # only significant risk contributors
                    feat_risk.append((z_col.replace("_z", ""), round(zv, 2),
                                      round(contribution, 3)))
            feat_risk.sort(key=lambda x: -x[2])
            top_risk = feat_risk[:5]

        return {
            "host": host,
            "ts": ts,
            "health_score": health_score,
            "risk_probability": round(risk_prob, 4),
            "polls_collected": len(self._host_history[host]),
            "using_fleet_norm": len(self._host_history[host]) < self._min_polls,
            "top_risk_features": top_risk,
        }

    def get_host_status(self, host):
        """Return current state for a host (debug/monitoring)."""
        history = self._host_history.get(host, deque())
        return {
            "host": host,
            "polls": len(history),
            "has_model": self._model is not None,
            "using_fleet_norm": len(history) < self._min_polls,
            "config_keys": sorted(self._host_config.get(host, {}).keys()),
            "feature_cols": len(self._feature_cols),
        }

    def get_all_scores(self):
        """Return latest score for all known hosts."""
        results = {}
        for host in self._host_history:
            history = self._host_history[host]
            if not history:
                continue
            last = history[-1]
            # Re-score from last snapshot
            z_values = self._zscore(host, last)
            risk = self._predict(z_values)
            results[host] = {
                "health_score": round(1.0 - risk, 4),
                "risk_probability": round(risk, 4),
                "polls": len(history),
                "last_ts": last.get("ts", "?"),
            }
        return results


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone batch scoring from SQLite or CSV
# ─────────────────────────────────────────────────────────────────────────────

def score_from_sqlite(db_path, model_path, config_path, out_path=None):
    """
    Score all protocol data in a SQLite database (from mds_unified_sampler).
    """
    import csv
    import sqlite3

    scorer = ProtocolHealthScorer(
        model_path=model_path,
        config_path=config_path,
    )

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Get all timestamps × hosts from protocol_metrics
    ts_hosts = conn.execute(
        "SELECT DISTINCT ts, host FROM protocol_metrics ORDER BY host, ts"
    ).fetchall()

    results = []
    for row in ts_hosts:
        ts, host = row["ts"], row["host"]

        # Load dynamic metrics for this (ts, host) → {vsan: {metric: val}}
        dyn_rows = conn.execute(
            "SELECT vsan, metric, value FROM protocol_metrics "
            "WHERE ts=? AND host=?",
            (ts, host),
        ).fetchall()

        vsan_metrics = defaultdict(dict)
        for r in dyn_rows:
            vsan_metrics[r["vsan"]][r["metric"]] = r["value"]

        # Load config metrics (latest before this ts)
        cfg_rows = conn.execute(
            "SELECT vsan, metric, value FROM protocol_config "
            "WHERE host=? AND ts <= ? ORDER BY ts DESC",
            (host, ts),
        ).fetchall()

        config_metrics = defaultdict(dict)
        seen = set()
        for r in cfg_rows:
            key = (r["vsan"], r["metric"])
            if key not in seen:
                config_metrics[r["vsan"]][r["metric"]] = r["value"]
                seen.add(key)

        score = scorer.ingest_and_score(
            host, ts, dict(vsan_metrics),
            dict(config_metrics) if config_metrics else None,
        )
        results.append(score)

    conn.close()

    # Write results
    if out_path:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "ts", "host", "health_score", "risk_probability",
                "polls_collected", "using_fleet_norm",
            ])
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "ts": r["ts"],
                    "host": r["host"],
                    "health_score": r["health_score"],
                    "risk_probability": r["risk_probability"],
                    "polls_collected": r["polls_collected"],
                    "using_fleet_norm": r["using_fleet_norm"],
                })
        print("[scorer] Wrote %d scores to %s" % (len(results), out_path),
              file=sys.stderr)

    # Summary
    print("\n" + "=" * 72)
    print("PROTOCOL HEALTH — LIVE SCORING RESULTS")
    print("=" * 72)
    hosts = sorted(set(r["host"] for r in results))
    for host in hosts:
        host_scores = [r for r in results if r["host"] == host]
        scores = [r["health_score"] for r in host_scores]
        n = len(scores)
        mean_s = sum(scores) / n if n else 0
        min_s = min(scores) if scores else 0
        max_s = max(scores) if scores else 0
        below_80 = sum(1 for s in scores if s < 0.80)
        print("  %s  (n=%d)" % (host, n))
        print("    health_score:  mean=%.3f  min=%.3f  max=%.3f  <0.80: %d" % (
            mean_s, min_s, max_s, below_80))
        # Last score details
        if host_scores:
            last = host_scores[-1]
            print("    latest:  score=%.4f  risk=%.4f  polls=%d  fleet_norm=%s" % (
                last["health_score"], last["risk_probability"],
                last["polls_collected"], last["using_fleet_norm"]))
            if last["top_risk_features"]:
                print("    top_risk: %s" % last["top_risk_features"])
    print("=" * 72)

    return results


def score_from_csv(metrics_csv, config_csv, model_path, config_path,
                   out_path=None):
    """
    Score all protocol data from CSV files (from mds_protocol_sampler).
    """
    import csv

    scorer = ProtocolHealthScorer(
        model_path=model_path,
        config_path=config_path,
    )

    # Read long-format metrics CSV → group by (ts, host)
    ts_host_data = defaultdict(lambda: defaultdict(dict))
    with open(metrics_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = row.get("ts", "")
            host = row.get("host", "")
            vsan = int(row.get("vsan", 0))
            metric = row.get("metric", "")
            try:
                value = float(row.get("value", 0))
            except (ValueError, TypeError):
                continue
            ts_host_data[(ts, host)][vsan][metric] = value

    # Read config CSV
    config_data = defaultdict(lambda: defaultdict(dict))
    if config_csv and os.path.exists(config_csv):
        with open(config_csv, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = row.get("ts", "")
                host = row.get("host", "")
                vsan = int(row.get("vsan", 0))
                metric = row.get("metric", "")
                try:
                    value = float(row.get("value", 0))
                except (ValueError, TypeError):
                    continue
                config_data[(ts, host)][vsan][metric] = value

    # Sort by (host, ts) and score
    sorted_keys = sorted(ts_host_data.keys(), key=lambda x: (x[1], x[0]))

    results = []
    last_config = {}
    for ts, host in sorted_keys:
        vsan_metrics = dict(ts_host_data[(ts, host)])

        # Find matching or latest config
        cfg_key = (ts, host)
        if cfg_key in config_data:
            last_config[host] = dict(config_data[cfg_key])

        score = scorer.ingest_and_score(
            host, ts, vsan_metrics,
            last_config.get(host),
        )
        results.append(score)

    # Write + summarize
    if out_path:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "ts", "host", "health_score", "risk_probability",
                "polls_collected", "using_fleet_norm",
            ])
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "ts": r["ts"],
                    "host": r["host"],
                    "health_score": r["health_score"],
                    "risk_probability": r["risk_probability"],
                    "polls_collected": r["polls_collected"],
                    "using_fleet_norm": r["using_fleet_norm"],
                })
        print("[scorer] Wrote %d scores to %s" % (len(results), out_path),
              file=sys.stderr)

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    ap = argparse.ArgumentParser(
        description="Live protocol health scoring (batch mode from SQLite/CSV)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--db", default=None,
                    help="SQLite database from mds_unified_sampler")
    ap.add_argument("--metrics-csv", default=None,
                    help="protocol_metrics.csv from mds_protocol_sampler")
    ap.add_argument("--config-csv", default=None,
                    help="protocol_config.csv from mds_protocol_sampler")
    ap.add_argument("--model",
                    default=os.path.join(_HERE, "exported_models",
                                         "protocol_health_model.pkl"),
                    help="Path to trained protocol_health_model.pkl")
    ap.add_argument("--config",
                    default=os.path.join(_HERE, "exported_models",
                                         "switch_health_score_config.json"),
                    help="Path to switch_health_score_config.json")
    ap.add_argument("--out", default=None,
                    help="Output CSV path for scores")
    args = ap.parse_args()

    if args.db:
        score_from_sqlite(args.db, args.model, args.config, args.out)
    elif args.metrics_csv:
        score_from_csv(args.metrics_csv, args.config_csv,
                       args.model, args.config, args.out)
    else:
        ap.error("Specify --db (SQLite) or --metrics-csv (CSV source)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
