# counterfactual_engine.py
# Counterfactual Impact Engine for Academic Stock Market System v5
# ==================================================================
#
# This module provides "what-if" analysis by simulating the removal of
# one or more time-point nodes from the academic time-series, then
# recomputing all indices and measuring the resulting deltas.
#
# IMPORTANT INTERPRETIVE NOTES:
#   - All results are conditional on the model assumptions embedded in
#     indices_calculator.compute_base_indices().
#   - Removal of a node is a *mathematical* operation within the model;
#     it does NOT imply that any real-world paper, author, or research
#     programme should be suppressed or censored.
#   - Scores reflect structural dependency within the model, not value
#     judgments about the removed data.
#
# Extensions implemented:
#   [EXT-A] Dependency Centrality Scoring
#   [EXT-B] Cascading Impact Simulation
#   [EXT-C] Shock Absorption Metric
#   [EXT-D] Multi-Node Scenario Support
#   [EXT-E] Result Serialization (JSON)

from __future__ import annotations

import json
import copy
import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from indices_calculator import compute_base_indices

EPS = 1e-9

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class NodeDelta:
    """Per-index absolute and relative delta when a node is removed."""
    index_name: str
    baseline_value: float
    counterfactual_value: float
    absolute_delta: float
    relative_delta_pct: float


@dataclass
class CounterfactualResult:
    """Result of removing one or more nodes from the time-series."""
    removed_indices: List[int]
    removed_dates: List[str]
    deltas: Dict[str, NodeDelta]
    baseline_summary: Dict[str, float]
    counterfactual_summary: Dict[str, float]
    cascade_trace: Optional[List[Dict[str, float]]] = None
    shock_absorption: Optional[ShockAbsorptionResult] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class ShockAbsorptionResult:
    """How quickly the system recovers after node removal."""
    recovery_curve: List[float]       # residual deviation at each step
    stabilization_step: int           # step at which deviation < threshold
    stabilization_pct: float          # final residual as % of initial shock
    half_life_steps: Optional[int]    # steps to halve the initial shock


@dataclass
class DependencyCentralityResult:
    """Systemic dependency score for each node. [EXT-A]"""
    scores: Dict[int, float]          # node index -> score
    ranked_indices: List[int]         # sorted by descending score
    mean_score: float
    std_score: float


@dataclass
class CascadeStep:
    """Single time-step in a cascading impact simulation. [EXT-B]"""
    step: int
    index_values: Dict[str, float]
    deltas_from_previous: Dict[str, float]


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

# The set of main index columns we track for counterfactual deltas.
INDEX_COLS = ["total", "NQ", "DJ", "CPH", "AVI", "AMI"]


class CounterfactualEngine:
    """
    Counterfactual Impact Engine.

    Given a processed DataFrame (output of ``compute_base_indices``), this
    engine lets callers remove one or more time-point rows and observe how
    the system-wide indices change.

    Parameters
    ----------
    df : pd.DataFrame
        The **raw** input DataFrame (pre-index-computation columns such as
        ``date``, ``p``, ``c``, ``r``, ``e``, ``g``, ``n_new``, ``x``, ``d``).
        If the caller passes in an already-computed frame, the engine will
        still work; it re-runs ``compute_base_indices`` internally.
    """

    # Columns that are required *inputs* to ``compute_base_indices``
    _INPUT_COLS = ["date", "p", "c", "r", "e", "g", "n_new", "x", "d"]

    def __init__(self, df: pd.DataFrame):
        self._raw = df.copy().sort_values("date").reset_index(drop=True)
        self._n = len(self._raw)

        # Ensure we have the required input columns
        for col in self._INPUT_COLS:
            if col not in self._raw.columns:
                if col == "date":
                    raise ValueError("Input DataFrame must contain a 'date' column.")
                self._raw[col] = 0.0

        # Pre-compute the baseline (full dataset)
        self._baseline = compute_base_indices(self._raw.copy())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        return self._n

    @property
    def baseline(self) -> pd.DataFrame:
        return self._baseline.copy()

    def _recompute_without(self, indices_to_remove: List[int]) -> pd.DataFrame:
        """Drop rows at *indices_to_remove* and recompute indices."""
        keep_mask = ~self._raw.index.isin(indices_to_remove)
        reduced = self._raw.loc[keep_mask].copy().reset_index(drop=True)
        if reduced.empty:
            # Edge case: everything removed — return empty frame
            return pd.DataFrame(columns=self._baseline.columns)
        return compute_base_indices(reduced)

    @staticmethod
    def _summarise(df: pd.DataFrame, cols: List[str]) -> Dict[str, float]:
        """Return mean of each column across the entire frame."""
        out = {}
        for c in cols:
            if c in df.columns and len(df) > 0:
                out[c] = float(df[c].mean())
            else:
                out[c] = 0.0
        return out

    # ------------------------------------------------------------------
    # [CORE] Single-node or multi-node removal
    # ------------------------------------------------------------------

    def remove_nodes(
        self,
        indices: Union[int, List[int]],
        run_cascade: bool = False,
        cascade_steps: int = 5,
        run_shock_absorption: bool = False,
        shock_threshold: float = 0.05,
    ) -> CounterfactualResult:
        """
        Remove one or more nodes and compute the impact.

        Parameters
        ----------
        indices : int or list of int
            Row indices (0-based) to remove.
        run_cascade : bool
            If True, run the cascading impact simulation [EXT-B].
        cascade_steps : int
            Number of propagation steps for the cascade simulation.
        run_shock_absorption : bool
            If True, compute the shock absorption metric [EXT-C].
        shock_threshold : float
            Residual deviation (as fraction of initial shock) below which
            we declare the system "stabilised".

        Returns
        -------
        CounterfactualResult
        """
        if isinstance(indices, int):
            indices = [indices]
        # Validate
        indices = sorted(set(idx for idx in indices if 0 <= idx < self._n))
        if not indices:
            raise ValueError("No valid node indices provided.")

        # Recompute
        cf_df = self._recompute_without(indices)

        # Summaries
        bl_summary = self._summarise(self._baseline, INDEX_COLS)
        cf_summary = self._summarise(cf_df, INDEX_COLS)

        # Deltas
        deltas: Dict[str, NodeDelta] = {}
        for col in INDEX_COLS:
            bv = bl_summary[col]
            cv = cf_summary[col]
            ad = cv - bv
            rd = (ad / (abs(bv) + EPS)) * 100.0
            deltas[col] = NodeDelta(
                index_name=col,
                baseline_value=round(bv, 6),
                counterfactual_value=round(cv, 6),
                absolute_delta=round(ad, 6),
                relative_delta_pct=round(rd, 4),
            )

        # Removed dates
        removed_dates = []
        for idx in indices:
            d = self._raw.loc[idx, "date"]
            removed_dates.append(str(d)[:10] if pd.notna(d) else "N/A")

        # Optional: cascade trace [EXT-B]
        cascade_trace = None
        if run_cascade:
            cascade_trace = self._cascade_simulation(indices, cascade_steps)

        # Optional: shock absorption [EXT-C]
        shock_result = None
        if run_shock_absorption:
            shock_result = self._shock_absorption(indices, shock_threshold)

        return CounterfactualResult(
            removed_indices=indices,
            removed_dates=removed_dates,
            deltas=deltas,
            baseline_summary=bl_summary,
            counterfactual_summary=cf_summary,
            cascade_trace=cascade_trace,
            shock_absorption=shock_result,
            metadata={
                "engine_version": "1.0.0",
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "n_total_nodes": self._n,
                "n_removed": len(indices),
                "disclaimer": (
                    "Results are conditional on model assumptions. "
                    "They do not constitute value judgments and should "
                    "not be used to justify suppression of research."
                ),
            },
        )

    # ------------------------------------------------------------------
    # [EXT-A] Dependency Centrality Scoring
    # ------------------------------------------------------------------

    def dependency_centrality(
        self,
        sample_size: Optional[int] = None,
        seed: int = 42,
    ) -> DependencyCentralityResult:
        """
        Compute a *systemic dependency score* for each node by measuring
        how much the composite index changes when that node is ablated.

        For large datasets, ``sample_size`` limits the number of nodes
        evaluated (randomly sampled).

        Parameters
        ----------
        sample_size : int or None
            If set, only evaluate this many nodes (randomly chosen).
        seed : int
            Random seed for sampling.

        Returns
        -------
        DependencyCentralityResult
        """
        rng = np.random.default_rng(seed)
        node_indices = list(range(self._n))

        if sample_size is not None and sample_size < self._n:
            node_indices = sorted(rng.choice(node_indices, size=sample_size, replace=False).tolist())

        bl_mean_total = float(self._baseline["total"].mean()) if "total" in self._baseline.columns else 0.0
        scores: Dict[int, float] = {}

        for idx in node_indices:
            cf_df = self._recompute_without([idx])
            if cf_df.empty or "total" not in cf_df.columns:
                scores[idx] = 0.0
                continue
            cf_mean = float(cf_df["total"].mean())
            # Score = absolute deviation normalised by baseline
            scores[idx] = abs(cf_mean - bl_mean_total) / (abs(bl_mean_total) + EPS)

        score_values = np.array(list(scores.values()))
        ranked = sorted(scores, key=lambda k: scores[k], reverse=True)

        return DependencyCentralityResult(
            scores=scores,
            ranked_indices=ranked,
            mean_score=float(score_values.mean()) if len(score_values) else 0.0,
            std_score=float(score_values.std()) if len(score_values) else 0.0,
        )

    # ------------------------------------------------------------------
    # [EXT-B] Cascading Impact Simulation
    # ------------------------------------------------------------------

    def _cascade_simulation(
        self, removed_indices: List[int], steps: int
    ) -> List[Dict[str, float]]:
        """
        Simulate secondary / tertiary effects after node removal.

        Approach: after the initial removal we iteratively propagate the
        shock by scaling neighbouring node inputs proportionally to the
        initial delta observed, decaying exponentially per step.

        Returns a list of dicts (one per step) mapping index names to
        their values at that step.
        """
        # Step 0: immediate counterfactual
        cf_df = self._recompute_without(removed_indices)
        bl_summary = self._summarise(self._baseline, INDEX_COLS)
        trace: List[Dict[str, float]] = []
        trace.append(self._summarise(cf_df, INDEX_COLS))

        if cf_df.empty:
            return trace

        # Compute initial shock vector (delta per column)
        initial_shock = {}
        for col in INDEX_COLS:
            initial_shock[col] = trace[0].get(col, 0.0) - bl_summary.get(col, 0.0)

        # Propagation: perturb the *raw* inputs of remaining nodes
        # proportionally to delta, with exponential decay
        decay_rate = 0.5  # each step absorbs half the remaining shock
        perturbed_raw = self._raw.drop(index=removed_indices).copy().reset_index(drop=True)

        for step in range(1, steps):
            decay = decay_rate ** step
            perturbation_strength = 0.01 * decay  # small perturbation

            # We propagate the shock through the citation count 'c' and
            # paper count 'p' — the two most fundamental inputs.
            for col in ["p", "c"]:
                if col in perturbed_raw.columns:
                    shock_sign = np.sign(initial_shock.get("total", 0))
                    noise = shock_sign * perturbation_strength * perturbed_raw[col].mean()
                    perturbed_raw[col] = (perturbed_raw[col] + noise).clip(lower=0)

            recomputed = compute_base_indices(perturbed_raw.copy())
            step_summary = self._summarise(recomputed, INDEX_COLS)
            trace.append(step_summary)

        return trace

    # ------------------------------------------------------------------
    # [EXT-C] Shock Absorption Metric
    # ------------------------------------------------------------------

    def _shock_absorption(
        self, removed_indices: List[int], threshold: float = 0.05
    ) -> ShockAbsorptionResult:
        """
        Measure how quickly the system stabilises after removal.

        We use the cascade trace (or generate one) and track how the
        deviation from baseline decays over steps.
        """
        max_steps = 15
        trace = self._cascade_simulation(removed_indices, steps=max_steps)
        bl_summary = self._summarise(self._baseline, INDEX_COLS)

        # Compute residual deviation at each step (RMS across indices)
        residuals: List[float] = []
        for step_vals in trace:
            diffs = []
            for col in INDEX_COLS:
                bv = bl_summary.get(col, 0.0)
                cv = step_vals.get(col, 0.0)
                diffs.append(((cv - bv) / (abs(bv) + EPS)) ** 2)
            residuals.append(float(np.sqrt(np.mean(diffs))))

        if not residuals:
            return ShockAbsorptionResult(
                recovery_curve=[], stabilization_step=0,
                stabilization_pct=0.0, half_life_steps=None,
            )

        initial_shock = residuals[0] if residuals[0] > 0 else EPS

        # Normalise to fraction of initial shock
        normalised = [r / initial_shock for r in residuals]

        # Find stabilisation step
        stab_step = len(normalised) - 1
        for i, v in enumerate(normalised):
            if v < threshold:
                stab_step = i
                break

        # Find half-life
        half_life = None
        for i, v in enumerate(normalised):
            if v < 0.5:
                half_life = i
                break

        return ShockAbsorptionResult(
            recovery_curve=[round(r, 6) for r in residuals],
            stabilization_step=stab_step,
            stabilization_pct=round(normalised[-1] * 100, 4),
            half_life_steps=half_life,
        )

    # ------------------------------------------------------------------
    # [EXT-D] Multi-Node Scenario Support (convenience wrappers)
    # ------------------------------------------------------------------

    def random_stress_test(
        self,
        n_remove: int = 3,
        n_trials: int = 10,
        seed: int = 42,
    ) -> List[CounterfactualResult]:
        """
        Randomly remove ``n_remove`` nodes ``n_trials`` times and return
        all results for stress-testing analysis.
        """
        rng = np.random.default_rng(seed)
        results = []
        for _ in range(n_trials):
            selected = sorted(rng.choice(self._n, size=min(n_remove, self._n), replace=False).tolist())
            res = self.remove_nodes(selected)
            results.append(res)
        return results

    def targeted_removal(
        self,
        criterion: str = "highest_p",
        n_remove: int = 3,
        **kwargs,
    ) -> CounterfactualResult:
        """
        Remove nodes selected by a targeting criterion.

        Supported criteria:
        - ``highest_p``: nodes with highest paper count
        - ``lowest_p``: nodes with lowest paper count
        - ``highest_total``: nodes with highest composite index
        - ``most_recent``: most recent time points
        - ``oldest``: oldest time points
        """
        df = self._baseline.copy()

        if criterion == "highest_p" and "p" in df.columns:
            ordered = df["p"].sort_values(ascending=False).index.tolist()
        elif criterion == "lowest_p" and "p" in df.columns:
            ordered = df["p"].sort_values(ascending=True).index.tolist()
        elif criterion == "highest_total" and "total" in df.columns:
            ordered = df["total"].sort_values(ascending=False).index.tolist()
        elif criterion == "most_recent":
            ordered = df["date"].sort_values(ascending=False).index.tolist()
        elif criterion == "oldest":
            ordered = df["date"].sort_values(ascending=True).index.tolist()
        else:
            ordered = list(range(self._n))

        selected = sorted(ordered[:n_remove])
        return self.remove_nodes(selected, **kwargs)

    # ------------------------------------------------------------------
    # [EXT-E] Result Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def result_to_dict(result: CounterfactualResult) -> dict:
        """Convert a CounterfactualResult to a JSON-serialisable dict."""
        d = {
            "removed_indices": result.removed_indices,
            "removed_dates": result.removed_dates,
            "deltas": {
                k: {
                    "index_name": v.index_name,
                    "baseline_value": v.baseline_value,
                    "counterfactual_value": v.counterfactual_value,
                    "absolute_delta": v.absolute_delta,
                    "relative_delta_pct": v.relative_delta_pct,
                }
                for k, v in result.deltas.items()
            },
            "baseline_summary": result.baseline_summary,
            "counterfactual_summary": result.counterfactual_summary,
            "metadata": result.metadata,
        }
        if result.cascade_trace is not None:
            d["cascade_trace"] = result.cascade_trace
        if result.shock_absorption is not None:
            sa = result.shock_absorption
            d["shock_absorption"] = {
                "recovery_curve": sa.recovery_curve,
                "stabilization_step": sa.stabilization_step,
                "stabilization_pct": sa.stabilization_pct,
                "half_life_steps": sa.half_life_steps,
            }
        return d

    @staticmethod
    def result_to_json(result: CounterfactualResult, indent: int = 2) -> str:
        """Serialise a CounterfactualResult to a JSON string."""
        return json.dumps(
            CounterfactualEngine.result_to_dict(result),
            indent=indent,
            ensure_ascii=False,
            default=str,
        )

    @staticmethod
    def centrality_to_json(
        result: DependencyCentralityResult, indent: int = 2
    ) -> str:
        """Serialise a DependencyCentralityResult to JSON."""
        d = {
            "scores": {str(k): round(v, 8) for k, v in result.scores.items()},
            "ranked_indices": result.ranked_indices,
            "mean_score": round(result.mean_score, 8),
            "std_score": round(result.std_score, 8),
        }
        return json.dumps(d, indent=indent, ensure_ascii=False)

    @staticmethod
    def batch_to_json(
        results: List[CounterfactualResult], indent: int = 2
    ) -> str:
        """Serialise a list of CounterfactualResults to JSON."""
        return json.dumps(
            [CounterfactualEngine.result_to_dict(r) for r in results],
            indent=indent,
            ensure_ascii=False,
            default=str,
        )
