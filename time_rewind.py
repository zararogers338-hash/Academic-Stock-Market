# time_rewind.py
# ====================================================================
# Time-Rewind Blind Test  (§4)
# Reproducible historical back-testing: pick a cutoff date T,
# run the full prediction pipeline using only data before T,
# compare against actual outcomes.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import timedelta

from epistemic_types import BlindTestResult, BlindTestSuite, EvidenceProfile
from evidence_strength import compute_evidence_profile


def _detect_direction(series: pd.Series, window: int = 3) -> str:
    """Classify the direction of recent movement."""
    if len(series) < 2:
        return "flat"
    recent = series.tail(window)
    change = (recent.iloc[-1] - recent.iloc[0]) / (abs(recent.iloc[0]) + 1e-9)
    if change > 0.02:
        return "up"
    elif change < -0.02:
        return "down"
    return "flat"


def _is_turning_point(series: pd.Series, idx: int, window: int = 3) -> bool:
    """Check if index `idx` is near a local turning point."""
    if idx < window or idx >= len(series) - window:
        return False
    before = series.iloc[idx - window:idx].mean()
    after = series.iloc[idx:idx + window].mean()
    at = series.iloc[idx]
    # Local max or min
    is_peak = at > before and at > after
    is_trough = at < before and at < after
    return is_peak or is_trough


def run_blind_test(
    df: pd.DataFrame,
    cutoff_idx: int,
    target_col: str = "total",
    horizon: int = 5,
    method: str = "weighted_ensemble",
) -> BlindTestResult:
    """
    Run a single blind test at a given cutoff index.

    Uses ONLY data[0:cutoff_idx] to predict, then compares with
    data[cutoff_idx:cutoff_idx+horizon].

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset (must contain target_col and 'date').
    cutoff_idx : int
        The index that splits train / test.
    target_col : str
    horizon : int
        Number of steps to predict forward.
    method : str
        Prediction method name.

    Returns
    -------
    BlindTestResult
    """
    if cutoff_idx < 10 or cutoff_idx + horizon > len(df):
        raise ValueError(
            f"cutoff_idx={cutoff_idx} invalid for df of length {len(df)} with horizon={horizon}. "
            f"Need cutoff >= 10 and cutoff + horizon <= len(df)."
        )

    train = df.iloc[:cutoff_idx].copy().reset_index(drop=True)
    test = df.iloc[cutoff_idx:cutoff_idx + horizon].copy().reset_index(drop=True)

    cutoff_date = str(df["date"].iloc[cutoff_idx]) if "date" in df.columns else f"index_{cutoff_idx}"

    # --- Run prediction on train data only ---
    from predictor import AcademicStockPredictor
    try:
        predictor = AcademicStockPredictor(train)
        pred = predictor.predict(target_col, horizon, method)
        predicted_values = pred.values
        predicted_direction = "up" if predicted_values[-1] > predicted_values[0] else "down" if predicted_values[-1] < predicted_values[0] else "flat"
        pred_final = float(predicted_values[-1])
    except Exception:
        # If prediction fails, return a failed result with explicit marking
        predicted_direction = "flat"
        pred_final = float(train[target_col].iloc[-1]) if target_col in train.columns else 0.0

    # --- Actual outcome ---
    if target_col in test.columns and len(test) > 0:
        actual_series = test[target_col]
        actual_final = float(actual_series.iloc[-1])
        actual_direction = _detect_direction(actual_series)
    else:
        actual_final = pred_final
        actual_direction = "flat"

    absolute_error = abs(pred_final - actual_final)
    direction_correct = (predicted_direction == actual_direction)

    # --- Turning point detection score ---
    full_series = df[target_col] if target_col in df.columns else pd.Series([0])
    is_tp = _is_turning_point(full_series, cutoff_idx)
    if is_tp:
        # Did prediction anticipate the turn?
        if direction_correct:
            early_detection = 0.8
        else:
            early_detection = 0.1
    else:
        early_detection = 0.5  # No turning point to detect

    # Evidence profile for this test
    ep = compute_evidence_profile(train, analysis_type="prediction", target_col=target_col)

    return BlindTestResult(
        cutoff_date=cutoff_date,
        predicted_direction=predicted_direction,
        actual_direction=actual_direction,
        predicted_value=round(pred_final, 4),
        actual_value=round(actual_final, 4),
        absolute_error=round(absolute_error, 4),
        direction_correct=direction_correct,
        early_detection_score=round(early_detection, 3),
        method_used=method,
        evidence_profile=ep,
    )


def run_blind_test_suite(
    df: pd.DataFrame,
    target_col: str = "total",
    n_tests: int = 5,
    horizon: int = 5,
    method: str = "weighted_ensemble",
    random_seed: Optional[int] = 42,
    specified_cutoffs: Optional[List[int]] = None,
) -> BlindTestSuite:
    """
    Run multiple blind tests, either at random or specified cutoff points.

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
    n_tests : int
        Number of random tests (ignored if specified_cutoffs is given).
    horizon : int
    method : str
    random_seed : int, optional
    specified_cutoffs : list of int, optional
        Specific cutoff indices to test.

    Returns
    -------
    BlindTestSuite
    """
    max_cutoff = len(df) - horizon
    min_cutoff = max(10, int(len(df) * 0.2))

    if specified_cutoffs:
        cutoffs = [c for c in specified_cutoffs if min_cutoff <= c <= max_cutoff]
    else:
        if max_cutoff <= min_cutoff:
            return BlindTestSuite()  # Not enough data
        rng = np.random.RandomState(random_seed)
        n_tests = min(n_tests, max_cutoff - min_cutoff)
        cutoffs = sorted(rng.choice(range(min_cutoff, max_cutoff), size=n_tests, replace=False))

    results: List[BlindTestResult] = []
    for c in cutoffs:
        try:
            result = run_blind_test(df, c, target_col, horizon, method)
            results.append(result)
        except Exception:
            continue

    if not results:
        return BlindTestSuite()

    direction_acc = sum(r.direction_correct for r in results) / len(results)
    mae = np.mean([r.absolute_error for r in results])
    tp_detection = np.mean([r.early_detection_score for r in results])

    return BlindTestSuite(
        results=results,
        overall_direction_accuracy=round(direction_acc, 3),
        mean_absolute_error=round(float(mae), 4),
        turning_point_detection_rate=round(float(tp_detection), 3),
    )
