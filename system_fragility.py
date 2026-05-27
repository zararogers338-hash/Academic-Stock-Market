# system_fragility.py
# ====================================================================
# System Fragility Map  (§5)
# Extends the counterfactual engine: automatically simulates removal
# of time points / structural nodes and measures impact on volatility,
# innovation index, and system health.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from epistemic_types import FragilityNode, FragilityMap

# We re-use the existing index computation
from indices_calculator import compute_base_indices


def _recompute_without(df: pd.DataFrame, remove_indices: List[int]) -> Optional[pd.DataFrame]:
    """
    Remove specified row indices, recompute all indices.
    Returns None if the remaining data is too small.
    """
    remaining = df.drop(index=remove_indices, errors="ignore").reset_index(drop=True)
    if len(remaining) < 5:
        return None
    # Only recompute if raw columns exist
    raw_cols = ["p", "c", "r", "e", "g", "n_new", "x", "d"]
    if all(c in remaining.columns for c in raw_cols):
        try:
            return compute_base_indices(remaining)
        except Exception:
            return remaining
    return remaining


def _compute_health_score(df: pd.DataFrame) -> float:
    """Simple composite health score 0-100."""
    scores = []
    if "NQ" in df.columns:
        scores.append(min(100, df["NQ"].mean()))
    if "DJ" in df.columns:
        scores.append(min(100, df["DJ"].mean()))
    if "CPH" in df.columns:
        scores.append(max(0, 100 - df["CPH"].mean()))
    return float(np.mean(scores)) if scores else 50.0


def compute_fragility_single(
    df: pd.DataFrame,
    remove_idx: int,
    baseline_stats: dict,
) -> Optional[FragilityNode]:
    """
    Compute fragility impact of removing a single time point.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset (with indices already computed).
    remove_idx : int
        Row index to remove.
    baseline_stats : dict
        Pre-computed baseline metrics.

    Returns
    -------
    FragilityNode or None
    """
    cf_df = _recompute_without(df, [remove_idx])
    if cf_df is None:
        return None

    # Volatility impact
    cf_vol = float(cf_df["AVI"].mean()) if "AVI" in cf_df.columns else 0
    vol_delta = (cf_vol - baseline_stats["avg_volatility"]) / (baseline_stats["avg_volatility"] + 1e-9) * 100

    # Innovation impact
    cf_nq = float(cf_df["NQ"].mean()) if "NQ" in cf_df.columns else 0
    nq_delta = (cf_nq - baseline_stats["avg_innovation"]) / (baseline_stats["avg_innovation"] + 1e-9) * 100

    # Health impact
    cf_health = _compute_health_score(cf_df)
    health_delta = (cf_health - baseline_stats["health_score"]) / (baseline_stats["health_score"] + 1e-9) * 100

    # Composite: larger absolute deltas → more fragile
    composite = min(1.0, (abs(vol_delta) + abs(nq_delta) + abs(health_delta)) / 100)

    node_date = str(df["date"].iloc[remove_idx]) if "date" in df.columns else f"idx_{remove_idx}"

    return FragilityNode(
        node_id=node_date,
        node_type="time_point",
        impact_on_volatility=round(vol_delta, 2),
        impact_on_innovation=round(nq_delta, 2),
        impact_on_health=round(health_delta, 2),
        composite_fragility=round(composite, 4),
    )


def compute_fragility_map(
    df: pd.DataFrame,
    sample_size: Optional[int] = None,
    random_seed: int = 42,
) -> FragilityMap:
    """
    Full fragility analysis: sample time points, remove each, measure impact.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with computed indices.
    sample_size : int, optional
        How many time points to test. Default: min(len(df), 20).
    random_seed : int

    Returns
    -------
    FragilityMap
    """
    if len(df) < 6:
        return FragilityMap(system_antifragility_score=0.0)

    # Baseline metrics
    baseline = {
        "avg_volatility": float(df["AVI"].mean()) if "AVI" in df.columns else 0,
        "avg_innovation": float(df["NQ"].mean()) if "NQ" in df.columns else 0,
        "health_score": _compute_health_score(df),
    }

    # Select sample indices
    n = len(df)
    if sample_size is None:
        sample_size = min(n, 20)
    sample_size = min(sample_size, n)

    rng = np.random.RandomState(random_seed)
    indices = sorted(rng.choice(range(n), size=sample_size, replace=False))

    nodes: List[FragilityNode] = []
    for idx in indices:
        node = compute_fragility_single(df, idx, baseline)
        if node is not None:
            nodes.append(node)

    if not nodes:
        return FragilityMap(system_antifragility_score=0.5)

    # Find most fragile
    nodes.sort(key=lambda n: n.composite_fragility, reverse=True)
    most_fragile = nodes[0].node_id if nodes else None

    # Antifragility: inverse of mean fragility
    mean_fragility = np.mean([n.composite_fragility for n in nodes])
    antifragility = round(max(0.0, 1.0 - mean_fragility), 3)

    # Build heatmap data
    heatmap = {
        "node_ids": [n.node_id for n in nodes],
        "volatility_impact": [n.impact_on_volatility for n in nodes],
        "innovation_impact": [n.impact_on_innovation for n in nodes],
        "health_impact": [n.impact_on_health for n in nodes],
        "composite": [n.composite_fragility for n in nodes],
    }

    return FragilityMap(
        nodes=nodes,
        most_fragile_node=most_fragile,
        system_antifragility_score=antifragility,
        heatmap_data=heatmap,
    )


def compute_field_removal_impact(
    df: pd.DataFrame,
    remove_fraction: float = 0.1,
    random_seed: int = 42,
) -> Dict[str, float]:
    """
    Simulate removing a fraction of data points and measure aggregate impact.
    Useful for assessing systemic resilience.

    Returns dict with delta percentages for each key metric.
    """
    n_remove = max(1, int(len(df) * remove_fraction))
    rng = np.random.RandomState(random_seed)
    remove_idx = rng.choice(range(len(df)), size=n_remove, replace=False).tolist()

    baseline_health = _compute_health_score(df)
    baseline_vol = float(df["AVI"].mean()) if "AVI" in df.columns else 0
    baseline_nq = float(df["NQ"].mean()) if "NQ" in df.columns else 0

    cf_df = _recompute_without(df, remove_idx)
    if cf_df is None:
        return {"error": "too few data points after removal"}

    cf_health = _compute_health_score(cf_df)
    cf_vol = float(cf_df["AVI"].mean()) if "AVI" in cf_df.columns else 0
    cf_nq = float(cf_df["NQ"].mean()) if "NQ" in cf_df.columns else 0

    return {
        "removed_count": n_remove,
        "health_delta_pct": round((cf_health - baseline_health) / (baseline_health + 1e-9) * 100, 2),
        "volatility_delta_pct": round((cf_vol - baseline_vol) / (baseline_vol + 1e-9) * 100, 2),
        "innovation_delta_pct": round((cf_nq - baseline_nq) / (baseline_nq + 1e-9) * 100, 2),
    }
