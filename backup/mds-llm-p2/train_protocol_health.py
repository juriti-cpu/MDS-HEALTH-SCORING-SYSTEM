#!/usr/bin/env python3
"""
train_protocol_health.py
────────────────────────
ML-based protocol health scoring model.

This is the PROTOCOL-HEALTH counterpart of train_health_model.py.
It trains a logistic regression + isotonic calibration model on the
protocol training data and writes the results ONLY to the
``components.protocol_health`` block in switch_health_score_config.json.

CRITICAL:  This script NEVER touches existing component models
(slow_drain, sfp, oversubscription, system_resources).  Adding
protocol_health is purely ADDITIVE.  Existing .pkl files and
component config blocks are preserved exactly as-is.

Architecture  (mirrors train_health_model.py):
    1. load_csv
    2. build_target (OR on sub-labels)
    3. drop_constant_features (zero-variance columns)
    4. temporal_split_three_way (70 / 10 / 20)
    5. per_host_zscore_fit / transform
    6. LogisticRegression(C=0.1, balanced) on train set
    7. isotonic calibration on cal set
    8. evaluate on test set (PR-AUC, Brier, threshold@recall>=0.80)
    9. extract_weights
   10. write_protocol_component_to_config (additive, rebalance weights)
   11. save model pickle
   12. score full dataset

Usage:
    .venv/bin/python3 train_protocol_health.py \\
        --csv /ws/juriti-bgl/proto_live/protocol_training.csv \\
        --write-config \\
        --model-out exported_models/protocol_health_model.pkl

    # Dry-run (evaluate only, don't write config):
    .venv/bin/python3 train_protocol_health.py \\
        --csv /ws/juriti-bgl/proto_live/protocol_training.csv
"""

import argparse
import json
import os
import pickle
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    precision_recall_curve,
)

try:
    import m2cgen as m2c
    _M2CGEN_AVAILABLE = True
except ImportError:
    _M2CGEN_AVAILABLE = False

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  Feature lists  (must match prepare_protocol_training.py)
# ─────────────────────────────────────────────────────────────────────────────

# Import feature lists from prepare module so they stay in sync
_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PREP_DIR)
from prepare_protocol_training import (
    GAUGE_FEATURES,
    DELTA_FEATURES,
    ROLLING_FEATURES,
    CONFIG_FEATURES,
    SUB_LABELS,
)

ALL_FEATURES = GAUGE_FEATURES + DELTA_FEATURES + ROLLING_FEATURES + CONFIG_FEATURES

_DEFAULT_CONFIG = os.path.join(
    _PREP_DIR, "exported_models", "switch_health_score_config.json"
)

# Default weight for protocol_health when added to the switch score
_DEFAULT_PROTOCOL_WEIGHT = 0.10


# ─────────────────────────────────────────────────────────────────────────────
#  Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[load] {len(df)} rows, {len(df.columns)} columns from {path}")

    # Parse timestamps — handle mixed tz-aware/naive from real vs synthetic data
    if "ts" in df.columns:
        # Strip timezone info first to avoid mixed-tz issues
        df["ts"] = df["ts"].astype(str).str.replace(r'\+\d{2}:\d{2}$', '', regex=True)
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
        df = df.dropna(subset=["ts"])

    # Coerce numeric columns
    for col in ALL_FEATURES + SUB_LABELS + ["target"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "host" not in df.columns:
        raise ValueError("Missing required column: host")
    return df


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Build composite target from available sub-labels (OR logic)."""
    available = [c for c in SUB_LABELS if c in df.columns]
    missing = [c for c in SUB_LABELS if c not in df.columns]
    if missing:
        print(f"[target] WARNING: missing sub-label columns: {missing}")

    # If target column already exists (from prepare_protocol_training.py), use it
    if "target" in df.columns:
        df = df.copy()
        df["target"] = df["target"].fillna(0).astype(int)
    elif available:
        df = df.copy()
        df["target"] = df[available].fillna(0).max(axis=1).astype(int)
    else:
        raise ValueError("No target or sub-label columns found.")

    pos = int(df["target"].sum())
    neg = int(len(df) - pos)
    ratio = (neg / pos) if pos else float("inf")
    print(f"[target] Positives: {pos}  Negatives: {neg}  Ratio: 1:{ratio:.1f}")

    # Per-label breakdown
    if available:
        print(f"[target] Sub-label breakdown:")
        for lbl in available:
            cnt = int(df[lbl].sum())
            if cnt > 0:
                print(f"    {lbl:45s} : {cnt}")
    return df


def drop_constant_features(df: pd.DataFrame, feature_cols: list) -> list:
    """
    Drop features that have zero variance in the training data.
    This is critical because many protocol counters are constant-zero
    on healthy (idle) switches.  Including them wastes model capacity
    and can cause numerical issues.
    """
    kept = []
    dropped = []
    for col in feature_cols:
        if col not in df.columns:
            dropped.append(col)
            continue
        vals = df[col].dropna()
        if len(vals) == 0:
            dropped.append(col)
            continue
        if vals.std() < 1e-10:
            dropped.append(col)
            continue
        kept.append(col)

    print(f"[features] Kept {len(kept)} features with variance, "
          f"dropped {len(dropped)} constant/missing features")
    if dropped:
        n_show = min(15, len(dropped))
        shown = dropped[:n_show]
        print(f"    Dropped (first {n_show}): {shown}")
        if len(dropped) > n_show:
            print(f"    ... and {len(dropped) - n_show} more")
    return kept


# ─────────────────────────────────────────────────────────────────────────────
#  Temporal splitting
# ─────────────────────────────────────────────────────────────────────────────

def temporal_split_three_way(
    df: pd.DataFrame,
    cal_frac: float = 0.10,
    test_frac: float = 0.20,
):
    """
    Per-host temporal split:  train < cal < test  (no leakage).
        |<── train (70%) ──>|<─ cal (10%) ─>|<── test (20%) ──>|
    """
    train_parts, cal_parts, test_parts = [], [], []
    for host, grp in df.groupby("host"):
        grp = grp.sort_values("ts")
        n = len(grp)
        train_end = int(n * (1.0 - cal_frac - test_frac))
        cal_end = int(n * (1.0 - test_frac))
        train_end = max(1, train_end)
        cal_end = max(train_end + 1, cal_end)
        cal_end = min(cal_end, n - 1)

        train_parts.append(grp.iloc[:train_end])
        cal_parts.append(grp.iloc[train_end:cal_end])
        test_parts.append(grp.iloc[cal_end:])

    train = pd.concat(train_parts).sort_values("ts").reset_index(drop=True)
    cal = pd.concat(cal_parts).sort_values("ts").reset_index(drop=True)
    test = pd.concat(test_parts).sort_values("ts").reset_index(drop=True)

    print(f"[split] Train: {len(train)}  Cal: {len(cal)}  Test: {len(test)}")
    for label, part in [("train", train), ("cal", cal), ("test", test)]:
        pos = int(part["target"].sum()) if "target" in part.columns else "?"
        print(f"         {label:6s}  positives={pos}")
    return train, cal, test


# ─────────────────────────────────────────────────────────────────────────────
#  Per-host z-scoring
# ─────────────────────────────────────────────────────────────────────────────

def per_host_zscore_fit(df: pd.DataFrame, feature_cols: list) -> dict:
    params = {}
    for host, grp in df.groupby("host"):
        params[host] = {}
        for col in feature_cols:
            if col not in grp.columns:
                continue
            mu = grp[col].mean()
            sigma = grp[col].std()
            if pd.isna(sigma) or sigma < 1e-8:
                sigma = 1.0
            params[host][col] = (float(mu), float(sigma))
    return params


def per_host_zscore_transform(
    df: pd.DataFrame,
    feature_cols: list,
    params: dict,
):
    result = df.copy()
    z_cols = []
    for col in feature_cols:
        z_col = f"{col}_z"
        z_cols.append(z_col)
        result[z_col] = np.nan

    for host, grp in result.groupby("host"):
        idx = grp.index
        for col in feature_cols:
            z_col = f"{col}_z"
            if col not in result.columns:
                continue
            if host in params and col in params[host]:
                mu, sigma = params[host][col]
            else:
                mu = float(result[col].mean())
                sigma = float(result[col].std() or 1.0)
            result.loc[idx, z_col] = (result.loc[idx, col] - mu) / sigma

    return result, z_cols


# ─────────────────────────────────────────────────────────────────────────────
#  Model training + calibration
# ─────────────────────────────────────────────────────────────────────────────

def train_model(X_train, y_train, C=0.1, random_state=42, model_type="logreg"):
    if model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        print("[train] RandomForest fitted  (n_estimators=100, max_depth=12, class_weight=balanced)")
    elif model_type == "extratrees":
        clf = ExtraTreesClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        print("[train] ExtraTrees fitted  (n_estimators=100, max_depth=12, class_weight=balanced)")
    else:
        clf = LogisticRegression(
            class_weight="balanced",
            C=C,
            max_iter=4000,
            solver="lbfgs",
            random_state=random_state,
        )
        clf.fit(X_train, y_train)
        print("[train] Logistic Regression fitted  (C={}, class_weight=balanced)".format(C))
    print("[train] {} features, {} training rows".format(X_train.shape[1], X_train.shape[0]))
    return clf


class _PlattWrapper:
    """Wraps a logistic regression as an isotonic-API-compatible calibrator."""
    def __init__(self, lr):
        self.lr = lr

    def predict(self, X):
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return self.lr.predict_proba(X)[:, 1]


class _CalibratedModel:
    """Wraps raw LR + isotonic calibrator into a single predict_proba."""
    def __init__(self, clf, iso):
        self.clf = clf
        self.iso = iso

    def predict_proba(self, X):
        raw = self.clf.predict_proba(X)[:, 1]
        cal = self.iso.predict(raw)
        return np.column_stack([1.0 - cal, cal])

    @property
    def coef_(self):
        return self.clf.coef_

    @property
    def intercept_(self):
        return self.clf.intercept_


def calibrate_model(clf, X_cal, y_cal, method="isotonic"):
    raw_probs = clf.predict_proba(X_cal)[:, 1]
    n_pos = int(y_cal.sum())

    if method == "isotonic" and n_pos < 20:
        print(f"[calibrate] Only {n_pos} positives in cal — switching to sigmoid")
        method = "sigmoid"

    if method == "sigmoid":
        platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        platt.fit(raw_probs.reshape(-1, 1), y_cal)
        iso = _PlattWrapper(platt)
    else:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_probs, y_cal)

    cal_probs = iso.predict(raw_probs)
    healthy_mask = y_cal == 0
    print(f"[calibrate] method={method}  cal_rows={len(y_cal)}  positives={n_pos}")
    print(f"[calibrate] Raw  P(abn) healthy mean={raw_probs[healthy_mask].mean():.4f} "
          f"→ Cal mean={cal_probs[healthy_mask].mean():.4f}")
    return _CalibratedModel(clf, iso)


# ─────────────────────────────────────────────────────────────────────────────
#  Evaluation + weight extraction
# ─────────────────────────────────────────────────────────────────────────────

def pick_threshold_at_recall(y_true, y_prob, min_recall=0.80):
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    prec = prec[:-1]
    rec = rec[:-1]
    if thr.size == 0:
        return 0.5
    ok = np.where(rec >= min_recall)[0]
    if ok.size == 0:
        return 0.5
    best_i = ok[np.argmax(prec[ok])]
    return float(thr[best_i])


def evaluate(clf, X_test, y_test, feature_names, raw_clf=None):
    y_prob = clf.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)

    thr = pick_threshold_at_recall(y_test, y_prob, min_recall=0.80)
    y_pred = (y_prob >= thr).astype(int)

    health = 1.0 - y_prob
    h_neg = health[y_test == 0]
    h_pos = health[y_test == 1]

    print("\n" + "=" * 72)
    print("EVALUATION  (protocol_health)")
    print("=" * 72)
    print(f"  PR-AUC (primary):  {pr_auc:.4f}")
    print(f"  Brier score:       {brier:.4f}  (0=perfect, 0.25=random)")
    print(f"  Threshold used:    {thr:.4f}  (max precision with recall>=0.80)")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=["healthy", "abnormal"]))

    print("  Score calibration check (health_score = 1 - P(abnormal)):")
    print(f"    Healthy rows (n={len(h_neg)}):  "
          f"mean={h_neg.mean():.3f}  p5={np.percentile(h_neg, 5):.3f}  "
          f"p25={np.percentile(h_neg, 25):.3f}  min={h_neg.min():.3f}  "
          f"<0.80: {int((h_neg < 0.80).sum())}")
    if len(h_pos) > 0:
        print(f"    Abnormal rows (n={len(h_pos)}):  "
              f"mean={h_pos.mean():.3f}  p75={np.percentile(h_pos, 75):.3f}  "
              f"max={h_pos.max():.3f}  "
              f"<0.80: {int((h_pos < 0.80).sum())}")
    print()

    # Coefficient extraction
    coef_model = raw_clf if raw_clf is not None else clf
    if hasattr(coef_model, "coef_"):
        coef = coef_model.coef_[0]
    elif hasattr(coef_model, "clf"):
        coef = coef_model.clf.coef_[0]
    else:
        coef = np.zeros(len(feature_names))

    feat_imp = sorted(
        zip(feature_names, coef), key=lambda x: abs(x[1]), reverse=True
    )

    print("\n  Feature importance (top 30 logistic coefficients on z-features):")
    print("  {:50s}  {:>10s}".format("Feature", "Coef"))
    for fname, c in feat_imp[:30]:
        bar = ("+" if c >= 0 else "-") * min(20, int(abs(c) * 3))
        print("  {:50s}  {:>+10.4f}  {}".format(fname, c, bar))
    if len(feat_imp) > 30:
        print(f"  ... and {len(feat_imp) - 30} more features")

    return {
        "pr_auc": round(float(pr_auc), 4),
        "brier": round(float(brier), 4),
        "threshold": round(float(thr), 6),
        "feature_coefs": {f: round(float(c), 8) for f, c in feat_imp},
    }


def extract_weights(eval_results):
    """Normalize coefficients by total absolute sum."""
    coefs = eval_results["feature_coefs"]
    total_abs = sum(abs(v) for v in coefs.values())
    if total_abs <= 0:
        print("[weights] WARNING: all coefficients are zero")
        return {}

    weights = {
        k: round(v / total_abs, 6)
        for k, v in coefs.items()
        if abs(v) > 1e-6
    }

    print("\n  Data-driven feature weights (top 20, signed, normalized):")
    print("  {:50s}  {:>10s}  {}".format("Feature", "Weight", "Direction"))
    top20 = sorted(weights.items(), key=lambda x: -abs(x[1]))[:20]
    for fname, w in top20:
        direction = "RISK  ↑bad" if w > 0 else "HEALTH↑good"
        print("  {:50s}  {:>+10.6f}  {}".format(fname, w, direction))

    pos_only = {
        k: v for k, v in coefs.items() if v > 1e-6
    }
    pos_total = sum(pos_only.values()) if pos_only else 1.0
    eval_results["positive_weights"] = {
        k: round(v / pos_total, 6)
        for k, v in sorted(pos_only.items(), key=lambda x: -x[1])
    }
    return weights


# ─────────────────────────────────────────────────────────────────────────────
#  Config writing  (ADDITIVE — only protocol_health, never touches others)
# ─────────────────────────────────────────────────────────────────────────────

def write_protocol_component_to_config(
    config_path: str,
    weights: dict,
    eval_results: dict,
    z_cols: list,
    fleet_means: dict,
    fleet_stds: dict,
    protocol_weight: float = _DEFAULT_PROTOCOL_WEIGHT,
):
    """
    Write protocol_health component to the switch health score config.

    CRITICAL INVARIANTS:
      1. Only modifies components.protocol_health — all other components
         are left EXACTLY as they were.
      2. Rebalances weight_summary so weights sum to 1.0 by proportionally
         scaling down existing component weights.
      3. Never deletes or re-orders existing components.
      4. Existing model .pkl files are never touched.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        cfg = json.load(f)

    components = cfg.get("components", {})

    # ── Build fallback norm params ───────────────────────────────────────
    fallback_params = {}
    for z_col in z_cols:
        raw_col = z_col[:-2] if z_col.endswith("_z") else z_col
        fallback_params[raw_col] = {
            "mean": round(float(fleet_means.get(raw_col, 0.0)), 6),
            "std": round(float(fleet_stds.get(raw_col, 1.0)), 6),
        }

    # ── Build coefficient table ──────────────────────────────────────────
    all_coefs = eval_results["feature_coefs"]
    total_abs = sum(abs(v) for v in all_coefs.values())
    coef_table = {}
    for feat, c in all_coefs.items():
        if abs(c) < 1e-6:
            continue
        coef_table[feat] = {
            "coefficient": round(float(c), 8),
            "direction": "risk" if c > 0 else "health",
            "abs_weight": round(abs(c) / total_abs, 6) if total_abs > 0 else 0.0,
        }

    # Positive-only weights
    pos_coefs = {k: v for k, v in all_coefs.items() if v > 1e-6}
    pos_total = sum(pos_coefs.values()) if pos_coefs else 1.0
    positive_weights = {
        "_note": "Risk-direction features only, normalized to sum=1.0.",
    }
    for k, v in sorted(pos_coefs.items(), key=lambda x: -x[1]):
        positive_weights[k] = round(v / pos_total, 6)

    # ── Write protocol_health component ──────────────────────────────────
    components["protocol_health"] = {
        "description": (
            "Protocol / control-plane health: monitors FSPF stability, "
            "RSCN storms, zone merge failures, FCNS errors, FLOGI churn, "
            "SMA alarms, and FCDOMAIN instability."
        ),
        "scoring_mode": "ml",
        "ml_model": {
            "ml_enabled": True,
            "type": "logistic_regression_isotonic_calibrated",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "health_score_formula":
                "ml_health_score = 1 - P(abnormal | z_features)",
            "pr_auc": eval_results["pr_auc"],
            "brier_score": eval_results["brier"],
            "decision_threshold": eval_results["threshold"],
            "normalization": {
                "strategy": "rolling_per_host",
                "norm_window_polls": 60,
                "min_polls_required": 10,
                "fallback": "fleet_wide_from_training",
                "note": (
                    "At inference time, compute mean/std from the last "
                    "norm_window_polls readings FOR THIS HOST.  "
                    "When a host has fewer than min_polls_required, "
                    "use fallback_norm_params (fleet-wide stats from training)."
                ),
            },
            "fallback_norm_params": fallback_params,
            "input_features": z_cols,
            "feature_coefs": coef_table,
            "positive_weights": positive_weights,
            "note": (
                "ml_health_score = 1 - P(abnormal).  "
                "Inputs are z-scored using rolling per-host stats.  "
                "Positive coef = risk factor.  Negative coef = health factor."
            ),
        },
        "sub_components": {
            lbl.replace("label_", ""): {
                "description": _SUB_COMPONENT_DESCRIPTIONS.get(lbl, lbl),
            }
            for lbl in SUB_LABELS
        },
    }

    # ── Rebalance weight_summary (ADDITIVE) ──────────────────────────────
    ws = cfg.get("weight_summary", {})
    if ws:
        # Remove old protocol_health entry if it exists (re-training)
        ws.pop("protocol_health", None)

        # Identify numeric weight entries (skip _note, _validation, etc.)
        numeric_keys = []
        for k, v in ws.items():
            if k.startswith("_"):
                continue
            try:
                float(v)
                numeric_keys.append(k)
            except (ValueError, TypeError):
                continue

        existing_total = sum(float(ws[k]) for k in numeric_keys)

        # Scale existing weights down proportionally to make room
        if existing_total > 0:
            scale = (1.0 - protocol_weight) / existing_total
            for k in numeric_keys:
                ws[k] = round(float(ws[k]) * scale, 6)

        ws["protocol_health"] = protocol_weight

        # Verify sum
        total = sum(float(ws[k]) for k in numeric_keys) + protocol_weight
        ws["_validation"] = "sum=%.6f" % total

    cfg["weight_summary"] = ws
    cfg["components"] = components

    # ── Write back ───────────────────────────────────────────────────────
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"[config] Wrote protocol_health component to {config_path}")
    print(f"[config]   scoring_mode=ml  normalization=rolling_per_host")
    print(f"[config]   {len(coef_table)} active coefs, "
          f"{len(fallback_params)} fallback features")
    print(f"[config]   protocol_health weight={protocol_weight}")

    # Show rebalanced weights
    print(f"\n  Rebalanced weight_summary:")
    for k, v in sorted(ws.items()):
        if k.startswith("_"):
            continue
        marker = " ← NEW" if k == "protocol_health" else ""
        print(f"    {k:40s} : {float(v):.6f}{marker}")


_SUB_COMPONENT_DESCRIPTIONS = {
    "label_fspf_instability":
        "FSPF SPF recomputation storms, error packets, checksum failures",
    "label_rscn_storm":
        "RSCN notification storms (SW-RSCN + non-SW-RSCN + CSWR bursts)",
    "label_zone_failure":
        "Zone change/merge reject spikes, active DB unavailable",
    "label_flogi_loss":
        "FLOGI session drops (device logout events)",
    "label_fcns_errors":
        "FCNS reject response spikes + deregistration storms (name-server errors)",
    "label_sma_alarm":
        "SMA alarm event spikes (threshold-crossing monitor)",
    "label_fcdomain_instability":
        "FC domain disruptive reconfigs, principal switch elections",
    "label_zone_merge_failure":
        "Zone merge failure (merge_status=failure, distribution error)",
    "label_fspf_adjacency_loss":
        "FSPF adjacency loss (dead interval expiry + neighbor transitions)",
    "label_multi_protocol_cascade":
        "Multi-protocol simultaneous failure (FSPF+RSCN+FCNS+Zone+FCDOMAIN)",
    "label_fc2_drops":
        "FC2 layer drop storms (tx/rx drops, tx errors, port down/up flaps, FLOGI churn)",
    "label_link_errors":
        "Link-layer errors (CRC/FCS, signal/sync loss, credit loss, output errors, FIB drops)",
    "label_sfp_degraded":
        "SFP transceiver degradation (Rx/Tx power margin, temperature, voltage, current)",
    "label_port_flap":
        "Port flap instability (link_flap_rate, intf init/error state spikes)",
    "label_env_thermal":
        "Environment over-temperature / sensor failure / fan degradation",
    "label_env_power":
        "PSU failure / power redundancy lost / insufficient power budget",
}


# ─────────────────────────────────────────────────────────────────────────────
#  Pure-Python logic.py generator  (for on_switch_health_scorer.py)
# ─────────────────────────────────────────────────────────────────────────────

def write_logic_py(
    path: str,
    clf_cal,
    z_cols: list,
    norm_params: dict,
    eval_results: dict,
    threshold: float,
):
    """
    Emit a pure-Python scorer (no sklearn/numpy/pickle) compatible with
    Python 3.5 used on NX-OS switches.  Mirrors the format already used by
    on_switch_health_scorer.py to load protocol_health_logic.
    """
    coef = clf_cal.clf.coef_[0]
    intercept = float(clf_cal.clf.intercept_[0])

    # Isotonic calibration breakpoints
    iso = clf_cal.iso
    if hasattr(iso, 'X_thresholds_'):
        calib_x = [float(v) for v in iso.X_thresholds_]
        calib_y = [float(v) for v in iso.y_thresholds_]
    elif hasattr(iso, 'X_'):
        calib_x = [float(v) for v in iso.X_]
        calib_y = [float(v) for v in iso.y_]
    else:
        # Sigmoid (Platt) wrapper — sample it
        calib_x = [0.0, 0.25, 0.5, 0.75, 1.0]
        calib_y = [float(iso.predict(np.array([v]))[0]) for v in calib_x]

    raw_features = [z[:-2] if z.endswith("_z") else z for z in z_cols]

    lines = []
    lines.append("# Auto-generated pure-Python logistic-regression scorer for protocol_health.")
    lines.append("# No sklearn / numpy / pickle required.  Python 3.5+ compatible.")
    lines.append("#")
    lines.append("# Model:  LogisticRegression(C=0.1, class_weight='balanced') + IsotonicRegression calibration")
    lines.append(f"# PR-AUC: {eval_results['pr_auc']:.4f}   Brier: {eval_results['brier']:.4f}   Threshold: {threshold:.6f}")
    lines.append(f"# Trained: {datetime.now(timezone.utc).isoformat()}")
    lines.append("#")
    lines.append("# Usage:")
    lines.append("#   from protocol_health_logic import score, FEATURES, THRESHOLD")
    lines.append("#   prob = score([z1, z2, ...])          # list of z-scored feature values")
    lines.append("#   risk = prob >= THRESHOLD             # True => abnormal")
    lines.append("#   health = 1.0 - prob")
    lines.append("")
    lines.append("import math")
    lines.append("")
    lines.append(f"THRESHOLD = {threshold}")
    lines.append("")
    lines.append(f"# ---------- {len(z_cols)} z-scored input features (order must match training) ----------")
    lines.append("FEATURES = [")
    for z in z_cols:
        lines.append(f"    '{z}',")
    lines.append("]")
    lines.append("")
    lines.append("# ---------- Logistic regression coefficients (same order as FEATURES) ----------")
    lines.append(f"INTERCEPT = {intercept!r}")
    lines.append("COEFFICIENTS = [")
    for z, c in zip(z_cols, coef):
        cv = round(float(c), 16)
        lines.append(f"    {cv!r},  # {z}")
    lines.append("]")
    lines.append("")
    lines.append("# ---------- Isotonic calibration breakpoints ----------")
    lines.append("# Piecewise-linear map:  sigmoid(logit) -> calibrated P(abnormal)")
    lines.append(f"CALIB_X = {calib_x!r}")
    lines.append(f"CALIB_Y = {calib_y!r}")
    lines.append("")
    lines.append("# ---------- Fleet-wide fallback normalization params ----------")
    lines.append("# Keys are the RAW feature names (without _z suffix).")
    lines.append("# At inference, z = (raw - mean) / std   (std clamped to 1e-9 to avoid div-by-zero).")
    lines.append("NORM_PARAMS = {")
    for raw in sorted(raw_features):
        p = norm_params.get(raw, {})
        mu = round(float(p.get("mean", 0.0)), 6)
        sd = round(float(p.get("std", 1.0)), 6)
        lines.append(f"    {raw!r}: {{\"mean\":  {mu}, \"std\":  {sd}}},")
    lines.append("}")
    lines.append("")
    lines.append("# ---------- Raw feature name list (without trailing _z, same order as FEATURES) ----------")
    lines.append("RAW_FEATURES = [f[:-2] if f.endswith(\"_z\") else f for f in FEATURES]")
    lines.append("")
    lines.append("# ========================== scoring functions ==========================")
    lines.append("")
    lines.append("def _sigmoid(x):")
    lines.append('    """Numerically-stable sigmoid."""')
    lines.append("    if x >= 0:")
    lines.append("        return 1.0 / (1.0 + math.exp(-x))")
    lines.append("    ex = math.exp(x)")
    lines.append("    return ex / (1.0 + ex)")
    lines.append("")
    lines.append("def _calibrate_prob(prob):")
    lines.append('    """Piecewise-linear interpolation on isotonic calibration curve."""')
    lines.append("    try:")
    lines.append("        v = float(prob)")
    lines.append("    except Exception:")
    lines.append("        return 0.0")
    lines.append("    if not CALIB_X or not CALIB_Y:")
    lines.append("        return max(0.0, min(1.0, v))")
    lines.append("    if len(CALIB_X) != len(CALIB_Y):")
    lines.append("        return max(0.0, min(1.0, v))")
    lines.append("    x = max(0.0, min(1.0, v))")
    lines.append("    if x <= CALIB_X[0]:")
    lines.append("        return float(CALIB_Y[0])")
    lines.append("    if x >= CALIB_X[-1]:")
    lines.append("        return float(CALIB_Y[-1])")
    lines.append("    idx = 1")
    lines.append("    while idx < len(CALIB_X) and x > CALIB_X[idx]:")
    lines.append("        idx += 1")
    lines.append("    x0 = float(CALIB_X[idx - 1])")
    lines.append("    x1 = float(CALIB_X[idx])")
    lines.append("    y0 = float(CALIB_Y[idx - 1])")
    lines.append("    y1 = float(CALIB_Y[idx])")
    lines.append("    if x1 <= x0:")
    lines.append("        return y1")
    lines.append("    ratio = (x - x0) / (x1 - x0)")
    lines.append("    return y0 + ratio * (y1 - y0)")
    lines.append("")
    lines.append("")
    lines.append("def score_raw(z_features):")
    lines.append('    """Compute raw sigmoid probability from z-scored features."""')
    lines.append("    logit = INTERCEPT")
    lines.append("    for i in range(len(COEFFICIENTS)):")
    lines.append("        try:")
    lines.append("            logit += COEFFICIENTS[i] * float(z_features[i])")
    lines.append("        except (IndexError, TypeError, ValueError):")
    lines.append("            pass")
    lines.append("    return _sigmoid(logit)")
    lines.append("")
    lines.append("")
    lines.append("def score(z_features):")
    lines.append('    """Full scoring pipeline: logistic regression -> sigmoid -> isotonic calibration."""')
    lines.append("    return _calibrate_prob(score_raw(z_features))")
    lines.append("")
    lines.append("")
    lines.append("def z_score_features(raw_dict):")
    lines.append('    """Z-score a dict of raw feature values using NORM_PARAMS."""')
    lines.append("    z_vals = []")
    lines.append("    for raw_name in RAW_FEATURES:")
    lines.append("        try:")
    lines.append("            val = float(raw_dict.get(raw_name, 0.0))")
    lines.append("        except Exception:")
    lines.append("            val = 0.0")
    lines.append("        params = NORM_PARAMS.get(raw_name)")
    lines.append("        if params:")
    lines.append("            mean = float(params.get(\"mean\", 0.0))")
    lines.append("            std = float(params.get(\"std\", 1.0))")
    lines.append("            if std < 1e-9:")
    lines.append("                std = 1e-9")
    lines.append("            z_vals.append((val - mean) / std)")
    lines.append("        else:")
    lines.append("            z_vals.append(val)")
    lines.append("    return z_vals")
    lines.append("")
    lines.append("")
    lines.append("def score_from_raw(raw_dict):")
    lines.append('    """End-to-end: raw feature dict -> z-score -> calibrated P(abnormal)."""')
    lines.append("    return score(z_score_features(raw_dict))")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("[logic] Wrote pure-Python scorer to {}".format(path))
    print("[logic]   {} features, threshold={:.6f}".format(len(z_cols), threshold))


def write_logic_py_tree(
    path,
    clf_cal,
    z_cols,
    norm_params,
    eval_results,
    threshold,
    model_type="rf",
):
    """
    Export a tree-ensemble (RF/ExtraTrees) protocol_health scorer to pure Python.
    Uses m2cgen to convert the sklearn tree ensemble to a nested if-else function,
    then wraps it with the same z-scoring / calibration / API as the LogReg scorer.
    Compatible with Python 3.5+ (NX-OS on-switch runtime).
    """
    if not _M2CGEN_AVAILABLE:
        print("[logic] WARNING: m2cgen not installed — cannot export tree logic. "
              "Install with: pip install m2cgen")
        return

    # Generate pure-Python tree code via m2cgen, rename 'score' to '_score_trees'
    raw_code = m2c.export_to_python(clf_cal.clf)
    raw_code = raw_code.replace("def score(input):", "def _score_trees(input):")

    # Isotonic calibration breakpoints
    iso = clf_cal.iso
    if hasattr(iso, "X_thresholds_"):
        calib_x = [float(v) for v in iso.X_thresholds_]
        calib_y = [float(v) for v in iso.y_thresholds_]
    elif hasattr(iso, "X_"):
        calib_x = [float(v) for v in iso.X_]
        calib_y = [float(v) for v in iso.y_]
    else:
        calib_x = [0.0, 0.25, 0.5, 0.75, 1.0]
        calib_y = [float(iso.predict(np.array([v]))[0]) for v in calib_x]

    raw_features = [z[:-2] if z.endswith("_z") else z for z in z_cols]
    model_label = (
        "RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced')"
        if model_type == "rf" else
        "ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight='balanced')"
    )

    lines = []
    lines.append("# Auto-generated pure-Python tree-ensemble scorer for protocol_health.")
    lines.append("# No sklearn / numpy / pickle required.  Python 3.5+ compatible.")
    lines.append("#")
    lines.append("# Model:  {} + IsotonicRegression calibration".format(model_label))
    lines.append("# PR-AUC: {:.4f}   Brier: {:.4f}   Threshold: {:.6f}".format(
        eval_results["pr_auc"], eval_results["brier"], threshold))
    lines.append("# Trained: {}".format(datetime.now(timezone.utc).isoformat()))
    lines.append("#")
    lines.append("# Usage:")
    lines.append("#   from protocol_health_logic import score, FEATURES, THRESHOLD")
    lines.append("#   prob = score([z1, z2, ...])          # list of z-scored feature values")
    lines.append("#   risk = prob >= THRESHOLD             # True => abnormal")
    lines.append("#   health = 1.0 - prob")
    lines.append("")
    lines.append("import math")
    lines.append("")
    lines.append("THRESHOLD = {}".format(threshold))
    lines.append("")
    lines.append("# ---------- {} z-scored input features (order must match training) ----------".format(
        len(z_cols)))
    lines.append("FEATURES = [")
    for z in z_cols:
        lines.append("    '{}',".format(z))
    lines.append("]")
    lines.append("")
    lines.append("# ---------- Isotonic calibration breakpoints ----------")
    lines.append("CALIB_X = {!r}".format(calib_x))
    lines.append("CALIB_Y = {!r}".format(calib_y))
    lines.append("")
    lines.append("# ---------- Fleet-wide fallback normalization params ----------")
    lines.append("NORM_PARAMS = {")
    for raw in sorted(raw_features):
        p = norm_params.get(raw, {})
        mu = round(float(p.get("mean", 0.0)), 6)
        sd = round(float(p.get("std", 1.0)), 6)
        lines.append("    {!r}: {{\"mean\":  {}, \"std\":  {}}},".format(raw, mu, sd))
    lines.append("}")
    lines.append("")
    lines.append("# ---------- Raw feature name list (same order as FEATURES) ----------")
    lines.append('RAW_FEATURES = [f[:-2] if f.endswith("_z") else f for f in FEATURES]')
    lines.append("")
    lines.append("# ========================== m2cgen tree logic ==========================")
    lines.append("# Generated by m2cgen from sklearn {} ensemble.".format(model_type.upper()))
    lines.append("# Each call takes a list of z-scored feature values in FEATURES order.")
    lines.append("# Returns [P(class_0), P(class_1)] — use [1] for P(abnormal).")
    lines.append("")
    lines.extend(raw_code.splitlines())
    lines.append("")
    lines.append("# ========================== scoring wrappers ==========================")
    lines.append("")
    lines.append("def _calibrate_prob(prob):")
    lines.append('    """Piecewise-linear interpolation on isotonic calibration curve."""')
    lines.append("    try:")
    lines.append("        v = float(prob)")
    lines.append("    except Exception:")
    lines.append("        return 0.0")
    lines.append("    if not CALIB_X or not CALIB_Y:")
    lines.append("        return max(0.0, min(1.0, v))")
    lines.append("    if len(CALIB_X) != len(CALIB_Y):")
    lines.append("        return max(0.0, min(1.0, v))")
    lines.append("    x = max(0.0, min(1.0, v))")
    lines.append("    if x <= CALIB_X[0]:")
    lines.append("        return float(CALIB_Y[0])")
    lines.append("    if x >= CALIB_X[-1]:")
    lines.append("        return float(CALIB_Y[-1])")
    lines.append("    idx = 1")
    lines.append("    while idx < len(CALIB_X) and x > CALIB_X[idx]:")
    lines.append("        idx += 1")
    lines.append("    x0 = float(CALIB_X[idx - 1])")
    lines.append("    x1 = float(CALIB_X[idx])")
    lines.append("    y0 = float(CALIB_Y[idx - 1])")
    lines.append("    y1 = float(CALIB_Y[idx])")
    lines.append("    if x1 <= x0:")
    lines.append("        return y1")
    lines.append("    ratio = (x - x0) / (x1 - x0)")
    lines.append("    return y0 + ratio * (y1 - y0)")
    lines.append("")
    lines.append("")
    lines.append("def score_raw(z_features):")
    lines.append('    """Compute raw tree-ensemble P(abnormal) from z-scored features."""')
    lines.append("    result = _score_trees(list(z_features))")
    lines.append("    if isinstance(result, list):")
    lines.append("        return float(result[1])  # P(class_1) from [P(0), P(1)]")
    lines.append("    return float(result)")
    lines.append("")
    lines.append("")
    lines.append("def score(z_features):")
    lines.append('    """Full scoring pipeline: tree ensemble -> isotonic calibration."""')
    lines.append("    return _calibrate_prob(score_raw(z_features))")
    lines.append("")
    lines.append("")
    lines.append("def z_score_features(raw_dict):")
    lines.append('    """Z-score a dict of raw feature values using NORM_PARAMS."""')
    lines.append("    z_vals = []")
    lines.append("    for raw_name in RAW_FEATURES:")
    lines.append("        try:")
    lines.append("            val = float(raw_dict.get(raw_name, 0.0))")
    lines.append("        except Exception:")
    lines.append("            val = 0.0")
    lines.append("        params = NORM_PARAMS.get(raw_name)")
    lines.append("        if params:")
    lines.append("            mean = float(params.get(\"mean\", 0.0))")
    lines.append("            std = float(params.get(\"std\", 1.0))")
    lines.append("            if std < 1e-9:")
    lines.append("                std = 1e-9")
    lines.append("            z_vals.append((val - mean) / std)")
    lines.append("        else:")
    lines.append("            z_vals.append(val)")
    lines.append("    return z_vals")
    lines.append("")
    lines.append("")
    lines.append("def score_from_raw(raw_dict):")
    lines.append('    """End-to-end: raw feature dict -> z-score -> calibrated P(abnormal)."""')
    lines.append("    return score(z_score_features(raw_dict))")

    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    kb = os.path.getsize(path) // 1024
    print("[logic] Wrote pure-Python tree scorer to {}".format(path))
    print("[logic]   {} features, threshold={:.6f},  file size: {}KB".format(
        len(z_cols), threshold, kb))


# ─────────────────────────────────────────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Train ML protocol health scoring model for MDS switches",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--csv", required=True,
        help="Protocol training CSV from prepare_protocol_training.py",
    )
    ap.add_argument("--config", default=_DEFAULT_CONFIG,
                    help="switch_health_score_config.json path")
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--model-type", default="logreg",
                    choices=["logreg", "rf", "extratrees"],
                    help="Model type: logreg (default), rf (RandomForest), extratrees")
    ap.add_argument("--C", type=float, default=0.1,
                    help="Logistic regression regularization (lower = more regularization)")
    ap.add_argument("--calibrate", action="store_true", default=True,
                    help="Apply isotonic calibration (default: on)")
    ap.add_argument("--no-calibrate", dest="calibrate", action="store_false")
    ap.add_argument("--write-config", action="store_true",
                    help="Write protocol_health component to config JSON")
    ap.add_argument("--protocol-weight", type=float, default=_DEFAULT_PROTOCOL_WEIGHT,
                    help="Weight for protocol_health in overall switch score")
    ap.add_argument("--model-out", default=None,
                    help="Path to save model pickle")
    ap.add_argument("--logic-out", default=None,
                    help="Path to write pure-Python scorer (protocol_health_logic.py). "
                         "Required by on_switch_health_scorer.py for Python 3.5 on-switch use.")
    ap.add_argument("--score-out", default=None,
                    help="Path to save scored dataset CSV")
    ap.add_argument("--min-recall", type=float, default=0.80,
                    help="Minimum recall for threshold selection")
    args = ap.parse_args()

    # ── 1. Load data ─────────────────────────────────────────────────────
    df = load_csv(args.csv)
    df = build_target(df)

    # ── 2. Feature selection: drop constant-zero features ────────────────
    print(f"\n[features] Starting with {len(ALL_FEATURES)} candidate features")
    feature_cols = drop_constant_features(df, ALL_FEATURES)

    # ── 3. Temporal split ────────────────────────────────────────────────
    train_df, cal_df, test_df = temporal_split_three_way(
        df, cal_frac=0.10, test_frac=args.test_frac,
    )

    # ── 4. Per-host z-scoring ────────────────────────────────────────────
    norm_params = per_host_zscore_fit(train_df, feature_cols)
    train_df, z_cols = per_host_zscore_transform(train_df, feature_cols, norm_params)
    cal_df, _ = per_host_zscore_transform(cal_df, feature_cols, norm_params)
    test_df, _ = per_host_zscore_transform(test_df, feature_cols, norm_params)
    print(f"[norm] {len(z_cols)} z-score features")

    X_train = train_df[z_cols].fillna(0).to_numpy()
    y_train = train_df["target"].to_numpy().astype(int)
    X_cal = cal_df[z_cols].fillna(0).to_numpy()
    y_cal = cal_df["target"].to_numpy().astype(int)
    X_test = test_df[z_cols].fillna(0).to_numpy()
    y_test = test_df["target"].to_numpy().astype(int)

    # ── 5. Normalization stats — healthy rows only ───────────────────────
    # Using only healthy (real) rows ensures z≈0 for healthy telemetry at
    # inference and z>>0 for anomalous patterns.  Mixed stats (healthy +
    # synthetic anomalous) would collapse the signal by pulling the mean
    # toward anomalous values, destroying RF split discriminability.
    # These stats are exported as NORM_PARAMS (on-switch z_score_features).
    _healthy_mask = (
        train_df["source"] == "real" if "source" in train_df.columns
        else train_df["target"] == 0
    )
    healthy_train = train_df[_healthy_mask]
    fleet_means = {
        col: float(healthy_train[col].mean() if col in healthy_train.columns else 0.0)
        for col in feature_cols
    }
    fleet_stds = {
        col: float((healthy_train[col].std() if col in healthy_train.columns else 1.0) or 1.0)
        for col in feature_cols
    }
    print("[norm] NORM_PARAMS fit on {} healthy training rows (target==0)".format(
        len(healthy_train)))

    # ── 6. Train ─────────────────────────────────────────────────────────
    # For tree models: train on healthy-fleet z-scores (same as NORM_PARAMS).
    # Trees are sensitive to exact split thresholds; any mismatch between
    # training and inference normalization causes false positives or misses.
    if args.model_type in ("rf", "extratrees"):
        def _fleet_z_matrix(df, f_cols, f_means, f_stds):
            X = np.zeros((len(df), len(f_cols)))
            for j, col in enumerate(f_cols):
                if col in df.columns:
                    mu    = f_means.get(col, 0.0)
                    sigma = max(f_stds.get(col, 1.0), 1e-9)
                    X[:, j] = (df[col].fillna(mu).values - mu) / sigma
            return X
        X_train = _fleet_z_matrix(train_df, feature_cols, fleet_means, fleet_stds)
        X_cal   = _fleet_z_matrix(cal_df,   feature_cols, fleet_means, fleet_stds)
        X_test  = _fleet_z_matrix(test_df,  feature_cols, fleet_means, fleet_stds)
        print("[norm] Tree model: X matrices recomputed with healthy-fleet z-scores")

    clf = train_model(X_train, y_train, C=args.C, model_type=args.model_type)

    # ── 7. Calibrate ─────────────────────────────────────────────────────
    raw_clf = clf
    if args.calibrate:
        n_pos_cal = int(y_cal.sum())
        if n_pos_cal < 3:
            print(f"[calibrate] WARNING: only {n_pos_cal} positives in cal — "
                  f"skipping calibration")
            clf_cal = clf
        else:
            clf_cal = calibrate_model(clf, X_cal, y_cal, method="isotonic")
    else:
        clf_cal = clf

    # ── 8. Evaluate on held-out test set ─────────────────────────────────
    eval_results = evaluate(clf_cal, X_test, y_test, z_cols, raw_clf=raw_clf)
    eval_results["fleet_means"] = fleet_means
    eval_results["fleet_stds"] = fleet_stds
    weights = extract_weights(eval_results)

    # ── 9. Write config (ADDITIVE — only protocol_health) ────────────────
    if args.write_config:
        write_protocol_component_to_config(
            args.config,
            weights,
            eval_results,
            z_cols,
            fleet_means,
            fleet_stds,
            protocol_weight=args.protocol_weight,
        )
    else:
        print("\n[config] --write-config not set; skipping config update")

    # ── 10. Save model pickle ────────────────────────────────────────────
    if args.model_out:
        model_dir = os.path.dirname(args.model_out)
        if model_dir and not os.path.exists(model_dir):
            os.makedirs(model_dir, exist_ok=True)
        with open(args.model_out, "wb") as f:
            pickle.dump(
                {
                    "model": clf_cal,
                    "raw_model": raw_clf,
                    "norm_params": norm_params,
                    "z_cols": z_cols,
                    "feature_cols": feature_cols,
                    "eval_results": {
                        k: v for k, v in eval_results.items()
                        if k not in ("fleet_means", "fleet_stds", "feature_coefs")
                    },
                },
                f,
            )
        print(f"[model] Saved to {args.model_out}")

    # ── 10b. Write pure-Python logic file (for on_switch_health_scorer) ──
    logic_out = args.logic_out
    if logic_out is None and args.model_out:
        # Default: same dir as model, named protocol_health_logic.py
        logic_out = os.path.join(
            os.path.dirname(args.model_out), "protocol_health_logic.py"
        )
    if logic_out and hasattr(clf_cal, "clf"):
        # Build fleet-wide norm_params dict for logic.py (keyed by raw feature name)
        logic_norm_params = {
            col: {"mean": fleet_means.get(col, 0.0), "std": fleet_stds.get(col, 1.0)}
            for col in feature_cols
        }
        if args.model_type in ("rf", "extratrees"):
            write_logic_py_tree(
                logic_out,
                clf_cal,
                z_cols,
                logic_norm_params,
                eval_results,
                threshold=eval_results["threshold"],
                model_type=args.model_type,
            )
        else:
            write_logic_py(
                logic_out,
                clf_cal,
                z_cols,
                logic_norm_params,
                eval_results,
                threshold=eval_results["threshold"],
            )
    elif logic_out:
        print("[logic] WARNING: calibrated model has no .clf attribute — skipping logic.py")

    # ── 11. Score full dataset ───────────────────────────────────────────
    df_full, z_cols_full = per_host_zscore_transform(df, feature_cols, norm_params)
    X_full = df_full[z_cols_full].fillna(0).to_numpy()
    y_prob_full = clf_cal.predict_proba(X_full)[:, 1]
    df_full["ml_health_score"] = np.round(1.0 - y_prob_full, 4)

    score_out = args.score_out or args.csv.replace(".csv", "_ml_scored.csv")
    df_full.to_csv(score_out, index=False)
    print(f"[score] Wrote {score_out}")

    # ── Final summary ────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("PROTOCOL HEALTH — SCORE DISTRIBUTION")
    print("=" * 72)
    for host, grp in df_full.groupby("host"):
        s = grp["ml_health_score"]
        src = grp.get("source", pd.Series(["?"] * len(grp)))
        real = s[src == "real"]
        synth = s[src.str.startswith("synth", na=False)]
        print(f"  {host:20s}")
        if len(real) > 0:
            print(f"    real  (n={len(real):4d})  "
                  f"mean={real.mean():.3f}  min={real.min():.3f}  <0.80: {int((real < 0.80).sum())}")
        if len(synth) > 0:
            print(f"    synth (n={len(synth):4d})  "
                  f"mean={synth.mean():.3f}  max={synth.max():.3f}  <0.80: {int((synth < 0.80).sum())}")

    print("\n" + "=" * 72)
    print("DONE — protocol_health model trained")
    print("=" * 72)
    print(f"  PR-AUC:            {eval_results['pr_auc']:.4f}")
    print(f"  Brier:             {eval_results['brier']:.4f}")
    print(f"  Threshold:         {eval_results['threshold']:.4f}")
    print(f"  Active features:   {len(feature_cols)}")
    print(f"  Training rows:     {len(train_df)}")
    print(f"  Failure modes:     16")
    if args.write_config:
        print(f"  Config updated:    {args.config}")
        print(f"  Weight:            {args.protocol_weight}")
    if logic_out:
        print(f"  Logic py:          {logic_out}")
    print(f"  NOTE: Existing components were NOT modified.")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
