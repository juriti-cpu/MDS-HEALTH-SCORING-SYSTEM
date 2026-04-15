#!/usr/bin/env python3
"""
switch_health_scorer.py
───────────────────────
Composite switch-level health score.

Combines all available component scores — protocol_health (ML),
system_resources (ML), slow_drain (on-switch tree), oversubscription
(on-switch tree), sfp_transceiver (ML) — into a single 0.0–1.0
switch_health score using weights from switch_health_score_config.json.

    switch_health = 1.0 - clamp(Σ(weight_i × risk_i), 0, 1)

When a component score is unavailable, its weight is redistributed
proportionally among available components (graceful degradation).

This module is designed to be:
  1) Imported by mds_unified_sampler.py as a callback
  2) Used by protocol_health_scorer.py for end-to-end scoring
  3) Run standalone for batch scoring from SQLite

Usage:
    from switch_health_scorer import SwitchHealthScorer

    scorer = SwitchHealthScorer(config_path="exported_models/switch_health_score_config.json")
    result = scorer.compute(
        protocol_health_score=0.95,
        system_resources_score=0.88,
        # ... other components as available
    )
    # result = {"switch_health": 0.92, "components": {...}, "weights_used": {...}}
"""
from __future__ import print_function

import json
import os
import sys
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))


class SwitchHealthScorer(object):
    """
    Combines component health scores into composite switch health.
    """

    # All known component names and their default weights
    # Median-normalized across all 10 Bayesian shrinkage v4 runs
    # (5 imputation methods x 2 prior modes; per-component median then normalize)
    # See calibration_study/calibration_study_results.json for full derivation.
    _DEFAULT_WEIGHTS = {
        "slow_drain_within_60s": 0.2358,
        "sfp_transceiver_health": 0.1904,
        "oversubscription_within_60s": 0.1417,
        "protocol_health": 0.2673,
        "system_resources": 0.1648,
    }

    # Alert thresholds
    _DEFAULT_THRESHOLDS = {
        "warning": 0.80,
        "degraded": 0.60,
        "critical": 0.40,
    }

    def __init__(self, config_path=None):
        self._weights = dict(self._DEFAULT_WEIGHTS)
        self._thresholds = dict(self._DEFAULT_THRESHOLDS)

        if config_path:
            self._load_config(config_path)

    def _load_config(self, path):
        """Load component weights and thresholds from config JSON."""
        if not os.path.exists(path):
            print("[composite] WARNING: config not found: %s  (using defaults)" % path,
                  file=sys.stderr)
            return
        with open(path) as f:
            cfg = json.load(f)

        # Load weights from weight_summary
        ws = cfg.get("weight_summary", {})
        for k, v in ws.items():
            if k.startswith("_"):
                continue
            try:
                self._weights[k] = float(v)
            except (ValueError, TypeError):
                continue

        # Load thresholds
        at = cfg.get("alert_thresholds", {})
        if at.get("switch_health_warning"):
            self._thresholds["warning"] = at["switch_health_warning"]
        if at.get("switch_health_degraded"):
            self._thresholds["degraded"] = at["switch_health_degraded"]
        if at.get("switch_health_critical"):
            self._thresholds["critical"] = at["switch_health_critical"]

        print("[composite] Loaded %d component weights from %s" % (
            len(self._weights), path), file=sys.stderr)

    def compute(self, **component_scores):
        """
        Compute composite switch health score.

        Args:
            **component_scores: keyword args of component_name=health_score (0.0–1.0)
                Each score is a HEALTH score (higher = healthier).
                Components not provided are excluded and their weight redistributed.

                Expected keys (any subset):
                    protocol_health_score       → maps to "protocol_health"
                    system_resources_score      → maps to "system_resources"
                    slow_drain_within_60s_score → maps to "slow_drain_within_60s"
                    oversubscription_within_60s_score → ...
                    sfp_transceiver_health_score → ...

                Alternative: use raw component names directly:
                    protocol_health=0.95, system_resources=0.88, ...

        Returns: dict {
            "switch_health":     float (0.0–1.0),
            "alert_level":       str ("healthy"|"warning"|"degraded"|"critical"),
            "components_used":   {name: {"health": h, "risk": r, "weight": w, "contribution": c}},
            "components_missing": [names],
            "weights_used":      {name: rebalanced_weight},
            "ts":                ISO timestamp,
        }
        """
        # Normalize key names: strip _score suffix, map to canonical names
        canonical = {}
        for key, val in component_scores.items():
            if val is None:
                continue
            name = key.replace("_score", "")
            canonical[name] = float(val)

        # Identify which components we have scores for
        available = {}
        missing = []
        for comp_name in self._weights:
            if comp_name in canonical:
                available[comp_name] = canonical[comp_name]
            else:
                missing.append(comp_name)

        if not available:
            return {
                "switch_health": None,
                "alert_level": "unknown",
                "components_used": {},
                "components_missing": list(self._weights.keys()),
                "weights_used": {},
                "ts": datetime.utcnow().isoformat(),
                "note": "No component scores available",
            }

        # Rebalance weights to sum to 1.0 across available components
        total_avail_weight = sum(self._weights[c] for c in available)
        if total_avail_weight <= 0:
            total_avail_weight = 1.0

        weights_used = {}
        for c in available:
            weights_used[c] = self._weights[c] / total_avail_weight

        # Compute weighted risk: Σ(weight × (1 - health))
        weighted_risk = 0.0
        components_detail = {}
        for comp_name, health_score in available.items():
            w = weights_used[comp_name]
            risk = 1.0 - max(0.0, min(1.0, health_score))
            contribution = w * risk
            weighted_risk += contribution
            components_detail[comp_name] = {
                "health": round(health_score, 4),
                "risk": round(risk, 4),
                "weight_original": round(self._weights.get(comp_name, 0), 4),
                "weight_rebalanced": round(w, 4),
                "risk_contribution": round(contribution, 4),
            }

        # Composite health = 1 - clamped weighted risk
        switch_health = max(0.0, min(1.0, 1.0 - weighted_risk))
        switch_health = round(switch_health, 4)

        # Alert level
        if switch_health >= self._thresholds["warning"]:
            alert_level = "healthy"
        elif switch_health >= self._thresholds["degraded"]:
            alert_level = "warning"
        elif switch_health >= self._thresholds["critical"]:
            alert_level = "degraded"
        else:
            alert_level = "critical"

        return {
            "switch_health": switch_health,
            "alert_level": alert_level,
            "components_used": components_detail,
            "components_missing": missing,
            "weights_used": {k: round(v, 4) for k, v in weights_used.items()},
            "ts": datetime.utcnow().isoformat(),
        }

    def get_weights(self):
        """Return current component weights."""
        return dict(self._weights)

    def get_thresholds(self):
        """Return current alert thresholds."""
        return dict(self._thresholds)


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone batch scoring from SQLite
# ─────────────────────────────────────────────────────────────────────────────

def batch_score_from_db(db_path, config_path, out_path=None):
    """
    Score from SQLite: combine protocol_health + system_resources scores
    (the two ML components that run off-switch).
    """
    import csv
    import sqlite3

    scorer = SwitchHealthScorer(config_path=config_path)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Check if health_scores table exists
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    if "health_scores" not in tables:
        print("[composite] No health_scores table in DB. Run protocol_health_scorer "
              "and system_resources_scorer first.", file=sys.stderr)
        conn.close()
        return []

    # Read all per-host scores
    rows = conn.execute(
        "SELECT ts, host, component, score FROM health_scores ORDER BY host, ts"
    ).fetchall()
    conn.close()

    if not rows:
        print("[composite] No health scores found in DB.", file=sys.stderr)
        return []

    # Group by (ts, host)
    from collections import defaultdict
    ts_host_scores = defaultdict(dict)
    for r in rows:
        ts_host_scores[(r["ts"], r["host"])][r["component"]] = r["score"]

    results = []
    for (ts, host), scores in sorted(ts_host_scores.items()):
        result = scorer.compute(**scores)
        result["host"] = host
        result["ts"] = ts
        results.append(result)

    # Write CSV output
    if out_path and results:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "ts", "host", "switch_health", "alert_level",
                "n_components", "components_missing",
            ])
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "ts": r["ts"],
                    "host": r["host"],
                    "switch_health": r["switch_health"],
                    "alert_level": r["alert_level"],
                    "n_components": len(r["components_used"]),
                    "components_missing": ",".join(r["components_missing"]),
                })
        print("[composite] Wrote %d scores to %s" % (len(results), out_path),
              file=sys.stderr)

    # Summary
    print("\n" + "=" * 72)
    print("COMPOSITE SWITCH HEALTH — SCORING RESULTS")
    print("=" * 72)
    hosts = sorted(set(r["host"] for r in results))
    for host in hosts:
        host_results = [r for r in results if r["host"] == host]
        healths = [r["switch_health"] for r in host_results if r["switch_health"] is not None]
        n = len(healths)
        if not n:
            print("  %s  (no scores)" % host)
            continue
        mean_h = sum(healths) / n
        alerts = {r["alert_level"] for r in host_results}
        comps = host_results[-1]["components_used"]
        missing = host_results[-1]["components_missing"]
        print("  %s  (n=%d)" % (host, n))
        print("    switch_health:  mean=%.3f  min=%.3f  max=%.3f" % (
            mean_h, min(healths), max(healths)))
        print("    alert_levels seen: %s" % sorted(alerts))
        print("    components: %s" % sorted(comps.keys()))
        if missing:
            print("    missing: %s" % missing)
        # Latest component details
        if comps:
            print("    latest component breakdown:")
            for cname, cdetail in sorted(comps.items(),
                                         key=lambda x: -x[1]["risk_contribution"]):
                print("      %-35s  health=%.3f  risk_contrib=%.4f" % (
                    cname, cdetail["health"], cdetail["risk_contribution"]))
    print("=" * 72)

    return results


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Composite switch health scorer (batch mode from SQLite)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--db", required=True,
                    help="SQLite database with health_scores table")
    ap.add_argument("--config",
                    default=os.path.join(_HERE, "exported_models",
                                         "switch_health_score_config.json"),
                    help="Path to switch_health_score_config.json")
    ap.add_argument("--out", default=None,
                    help="Output CSV path for composite scores")
    args = ap.parse_args()

    batch_score_from_db(args.db, args.config, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
