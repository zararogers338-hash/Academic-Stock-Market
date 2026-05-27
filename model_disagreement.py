# model_disagreement.py
# ====================================================================
# Model Disagreement Radar  (§3)
# Detects disagreement among multiple signal sources / models.
# When disagreement exceeds threshold, strong conclusions are blocked.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from epistemic_types import ModelOpinion, ModelDisagreementReport


# Direction encoding for numeric operations
_DIR_MAP = {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0}


def _signal_to_direction(signal: str) -> str:
    if "BUY" in signal.upper():
        return "bullish"
    elif "SELL" in signal.upper():
        return "bearish"
    return "neutral"


def _signal_to_strength(signal: str, confidence: float = 0.5) -> float:
    if "STRONG" in signal.upper():
        return min(1.0, confidence * 1.3)
    return confidence


def compute_model_disagreement(
    signal_sources: Dict[str, dict],
    threshold: float = 0.6,
) -> ModelDisagreementReport:
    """
    Compute disagreement across multiple signal/model sources.

    Parameters
    ----------
    signal_sources : dict
        Mapping of source_name -> {"direction": str, "strength": float, "value": float, "rationale": str}
        OR source_name -> signal dict from _compute_signals format.
    threshold : float
        Disagreement index above which strong conclusions are forbidden.

    Returns
    -------
    ModelDisagreementReport
    """
    opinions: List[ModelOpinion] = []

    for name, data in signal_sources.items():
        if isinstance(data, dict):
            # Handle _compute_signals format
            if "signal" in data:
                direction = _signal_to_direction(data["signal"])
                strength = _signal_to_strength(data["signal"], 0.6)
                value = float(data.get("value", 0)) if isinstance(data.get("value"), (int, float)) else 0.0
                rationale = data.get("desc", "")
            elif "direction" in data:
                direction = data["direction"]
                strength = float(data.get("strength", 0.5))
                value = float(data.get("value", 0.0))
                rationale = data.get("rationale", "")
            else:
                continue

            opinions.append(ModelOpinion(
                model_name=name,
                direction=direction,
                strength=strength,
                raw_value=value,
                rationale=rationale,
            ))

    if len(opinions) < 2:
        return ModelDisagreementReport(
            opinions=opinions,
            disagreement_index=0.0,
            consensus_direction=opinions[0].direction if opinions else None,
            strong_conclusion_allowed=True,
            threshold=threshold,
        )

    # ------------------------------------------------------------------
    # Compute disagreement index
    # ------------------------------------------------------------------
    # Encode directions numerically, weight by strength
    encoded = np.array([_DIR_MAP.get(o.direction, 0.0) * o.strength for o in opinions])

    # Method 1: Variance of weighted directional scores
    variance = np.var(encoded)
    # Max possible variance when half is +1 and half is -1
    max_var = 1.0

    # Method 2: Fraction of opinions that disagree with majority
    directions = [o.direction for o in opinions]
    from collections import Counter
    counts = Counter(directions)
    majority_dir, majority_count = counts.most_common(1)[0]
    dissent_frac = 1.0 - majority_count / len(opinions)

    # Combined disagreement: blend of variance and dissent fraction
    disagreement = 0.5 * min(1.0, variance / max_var) + 0.5 * dissent_frac

    # Consensus direction (only if disagreement is low enough)
    consensus = majority_dir if disagreement < threshold else None

    return ModelDisagreementReport(
        opinions=opinions,
        disagreement_index=round(disagreement, 3),
        consensus_direction=consensus,
        strong_conclusion_allowed=(disagreement < threshold),
        threshold=threshold,
    )


def compute_disagreement_from_signals(
    signals: dict,
    threshold: float = 0.6,
) -> ModelDisagreementReport:
    """
    Convenience: build disagreement report directly from the output
    of ai_native._compute_signals().

    Parameters
    ----------
    signals : dict
        Output of _compute_signals, expected keys: "overall", "confidence", "signals".
    threshold : float
    """
    sig_items = signals.get("signals", {})
    if not sig_items:
        return ModelDisagreementReport(threshold=threshold)

    sources = {}
    for name, info in sig_items.items():
        sources[name] = {
            "signal": info.get("signal", "HOLD"),
            "value": info.get("value", 0),
            "desc": info.get("desc", ""),
        }
    return compute_model_disagreement(sources, threshold)


def compute_disagreement_from_predictions(
    predictions: dict,
    actuals: Optional[Dict[str, float]] = None,
    threshold: float = 0.6,
) -> ModelDisagreementReport:
    """
    Build disagreement report from multiple prediction methods.

    Parameters
    ----------
    predictions : dict
        method_name -> PredictionResult (must have .values attribute)
    actuals : dict, optional
        target -> current actual value (for direction inference)
    threshold : float
    """
    sources = {}
    for method, pred in predictions.items():
        if hasattr(pred, "values") and len(pred.values) > 0:
            if hasattr(pred, "values") and len(pred.values) > 1:
                direction = "bullish" if pred.values[-1] > pred.values[0] else "bearish"
            else:
                direction = "neutral"
            strength = pred.confidence if hasattr(pred, "confidence") else 0.5
            sources[method] = {
                "direction": direction,
                "strength": float(strength),
                "value": float(pred.values[-1]),
                "rationale": getattr(pred, "method", method),
            }
    return compute_model_disagreement(sources, threshold)
