# evidence_strength.py
# ====================================================================
# Evidence Strength  (§2)
# Quantifies how much of a conclusion rests on data, model inference,
# or speculation.  Must be attached to every AnalysisResult.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from epistemic_types import EvidenceProfile


def compute_evidence_profile(
    df: pd.DataFrame,
    analysis_type: str = "general",
    target_col: str = "total",
    predictions: Optional[dict] = None,
    signals: Optional[dict] = None,
    n_models: int = 1,
) -> EvidenceProfile:
    """
    Compute an EvidenceProfile grounded in actual data characteristics.

    Approach
    --------
    * data_support  : driven by sample size, completeness, stability
    * model_inference: driven by model consistency / agreement
    * speculation    : residual — whatever data + model cannot cover

    Parameters
    ----------
    df : pd.DataFrame
        Working dataset.
    analysis_type : str
        "kline" | "prediction" | "signal" | "health" | "comparison" | "general"
    target_col : str
        Primary column being analysed.
    predictions : dict, optional
    signals : dict, optional
    n_models : int
        Number of independent models used.

    Returns
    -------
    EvidenceProfile
    """
    n = len(df)

    # ------------------------------------------------------------------
    # Sample size score  (0–1)
    # ------------------------------------------------------------------
    # Uses a logistic curve: score ≈ 0 when n < 5, ≈ 1 when n > 200
    sample_score = 1.0 / (1.0 + np.exp(-0.05 * (n - 50)))

    # ------------------------------------------------------------------
    # Data stability  (0–1)
    # ------------------------------------------------------------------
    stability = 0.5
    if target_col in df.columns and n > 2:
        series = pd.to_numeric(df[target_col], errors="coerce").dropna()
        if len(series) > 2:
            cv = series.std() / (series.mean() + 1e-9)
            # Lower CV → higher stability
            stability = max(0.0, min(1.0, 1.0 - cv))

    # ------------------------------------------------------------------
    # Data consistency  (0–1)
    # ------------------------------------------------------------------
    consistency = 0.5
    if target_col in df.columns and n > 5:
        series = pd.to_numeric(df[target_col], errors="coerce").dropna()
        if len(series) > 5:
            pct_changes = series.pct_change().dropna().abs()
            outlier_frac = (pct_changes > pct_changes.quantile(0.95)).mean()
            consistency = max(0.0, min(1.0, 1.0 - outlier_frac * 5))

    # ------------------------------------------------------------------
    # Completeness score  (0–1)
    # ------------------------------------------------------------------
    key_cols = [c for c in ["total", "NQ", "DJ", "CPH", "AVI", "AMI"] if c in df.columns]
    completeness = df[key_cols].notna().mean().mean() if key_cols else 0.5

    # ------------------------------------------------------------------
    # Model consistency  (0–1)
    # ------------------------------------------------------------------
    model_consistency = 0.5
    if signals:
        sig_items = signals.get("signals", {})
        if sig_items:
            directions = [s.get("signal", "HOLD") for s in sig_items.values()]
            from collections import Counter
            counts = Counter(directions)
            most_common_frac = counts.most_common(1)[0][1] / len(directions) if directions else 0.5
            model_consistency = most_common_frac

    if predictions:
        # Check directional agreement among predictions
        pred_dirs = []
        for tgt, pred in predictions.items():
            if hasattr(pred, "values") and len(pred.values) > 1:
                pred_dirs.append("up" if pred.values[-1] > pred.values[0] else "down")
        if pred_dirs:
            from collections import Counter
            c = Counter(pred_dirs)
            model_consistency = max(model_consistency, c.most_common(1)[0][1] / len(pred_dirs))

    # Confidence interval width (from predictions)
    ci_width = 0.0
    if predictions:
        for tgt, pred in predictions.items():
            if hasattr(pred, "upper_bound") and hasattr(pred, "lower_bound"):
                width = np.mean(pred.upper_bound - pred.lower_bound)
                mean_val = np.mean(np.abs(pred.values)) + 1e-9
                ci_width = max(ci_width, width / mean_val)

    # ------------------------------------------------------------------
    # Compose ratios
    # ------------------------------------------------------------------
    # Base data support from sample + stability + consistency + completeness
    raw_data = 0.3 * sample_score + 0.25 * stability + 0.25 * consistency + 0.2 * completeness

    # Model inference gets a boost if multiple models agree
    raw_model = 0.5 * model_consistency + 0.3 * (1.0 - min(1.0, ci_width)) + 0.2 * (min(n_models, 5) / 5)

    # Analysis type adjustments
    if analysis_type == "prediction":
        raw_data *= 0.7    # predictions are inherently more speculative
        raw_model *= 0.9
    elif analysis_type == "signal":
        raw_model *= 1.1   # signals rely heavily on model
    elif analysis_type == "health":
        raw_data *= 1.1    # health checks are mostly data-driven

    # Normalise to ratios summing to 1.0
    total = raw_data + raw_model
    speculation = max(0.05, 1.0 - min(0.95, total))
    data_ratio = raw_data / (raw_data + raw_model + 1e-9) * (1.0 - speculation)
    model_ratio = raw_model / (raw_data + raw_model + 1e-9) * (1.0 - speculation)

    return EvidenceProfile(
        data_support_ratio=round(data_ratio, 3),
        model_inference_ratio=round(model_ratio, 3),
        speculation_ratio=round(speculation, 3),
        sample_size=n,
        data_stability=round(stability, 3),
        data_consistency=round(consistency, 3),
        model_consistency=round(model_consistency, 3),
        confidence_interval_width=round(ci_width, 3),
    )
