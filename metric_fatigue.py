# metric_fatigue.py
# ====================================================================
# Metric Fatigue Detector  (§6)
# Automatic, continuous monitoring for:
#   - Abnormally rising inter-metric correlations  (redundancy)
#   - Metrics collapsing onto the same signal     (information loss)
#   - Goodhart's Law risk                          (metric gaming)
# Runs AUTOMATICALLY on every data load — not user-triggered.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from epistemic_types import MetricFatigueAlert, MetricFatigueReport


# Metrics we monitor
CORE_METRICS = ["NQ", "DJ", "CPH", "AVI", "AMI", "total"]

# Thresholds
CORRELATION_HIGH = 0.85           # Absolute correlation above this → alert
CORRELATION_CHANGE_THRESHOLD = 0.25  # |current - baseline| above this → alert
GOODHART_CPH_THRESHOLD = 70       # CPH repeatedly above this → Goodhart risk
REDUNDANCY_MEAN_THRESHOLD = 0.75  # Mean abs correlation above this → systemic redundancy


def _compute_correlation_matrix(df: pd.DataFrame, cols: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute pairwise Pearson correlations for available columns."""
    available = [c for c in cols if c in df.columns]
    if len(available) < 2:
        return {}
    corr = df[available].corr().to_dict()
    # Round for readability
    return {k: {k2: round(v2, 4) for k2, v2 in v.items()} for k, v in corr.items()}


def _compute_rolling_correlation(
    series_a: pd.Series, series_b: pd.Series, window: int = 10
) -> pd.Series:
    """Rolling Pearson correlation between two series."""
    return series_a.rolling(window, min_periods=max(5, window // 2)).corr(series_b)


def detect_metric_fatigue(
    df: pd.DataFrame,
    baseline_window_frac: float = 0.5,
) -> MetricFatigueReport:
    """
    Run the full metric fatigue scan.

    The scan compares the correlation structure in the recent window
    against a historical baseline.  This runs automatically whenever
    data is loaded or updated.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with computed indices.
    baseline_window_frac : float
        Fraction of data to use as historical baseline (from the start).

    Returns
    -------
    MetricFatigueReport
    """
    available = [c for c in CORE_METRICS if c in df.columns]
    if len(available) < 2 or len(df) < 10:
        return MetricFatigueReport()

    n = len(df)
    split = max(5, int(n * baseline_window_frac))

    baseline_df = df.iloc[:split]
    recent_df = df.iloc[split:]

    if len(recent_df) < 5:
        # Not enough recent data; use full df for current, first half for baseline
        recent_df = df
        baseline_df = df.iloc[:n // 2]

    # Correlation matrices
    corr_baseline = _compute_correlation_matrix(baseline_df, available)
    corr_current = _compute_correlation_matrix(recent_df, available)

    alerts: List[MetricFatigueAlert] = []

    # ------------------------------------------------------------------
    # 1. Pairwise correlation anomalies
    # ------------------------------------------------------------------
    all_abs_corrs = []
    for i, a in enumerate(available):
        for b in available[i + 1:]:
            curr_r = corr_current.get(a, {}).get(b, 0.0)
            base_r = corr_baseline.get(a, {}).get(b, 0.0)
            change = abs(curr_r) - abs(base_r)

            all_abs_corrs.append(abs(curr_r))

            # High absolute correlation → redundancy
            if abs(curr_r) > CORRELATION_HIGH:
                severity = "critical" if abs(curr_r) > 0.95 else "high"
                alerts.append(MetricFatigueAlert(
                    metric_pair=(a, b),
                    correlation=curr_r,
                    baseline_correlation=base_r,
                    correlation_change=round(change, 4),
                    alert_type="redundancy",
                    severity=severity,
                    description=f"{a} 与 {b} 高度相关 (r={curr_r:.3f})，可能传递重复信息 / "
                                f"{a} and {b} are highly correlated — possible redundancy",
                ))

            # Significant correlation increase → information collapse
            if change > CORRELATION_CHANGE_THRESHOLD:
                alerts.append(MetricFatigueAlert(
                    metric_pair=(a, b),
                    correlation=curr_r,
                    baseline_correlation=base_r,
                    correlation_change=round(change, 4),
                    alert_type="collapse",
                    severity="medium" if change < 0.4 else "high",
                    description=f"{a}—{b} 相关性显著上升 (Δ={change:+.3f})，指标独立性下降 / "
                                f"Correlation between {a} and {b} increased significantly",
                ))

    # ------------------------------------------------------------------
    # 2. Goodhart's Law risk detection
    # ------------------------------------------------------------------
    # Check if CPH (bubble index) shows patterns consistent with metric gaming:
    # prolonged high values combined with decreasing volatility (artificial stability)
    if "CPH" in df.columns and len(df) > 10:
        cph = df["CPH"]
        recent_cph = cph.tail(max(5, len(cph) // 4))
        high_frac = (recent_cph > GOODHART_CPH_THRESHOLD).mean()
        cph_vol_recent = recent_cph.std()
        cph_vol_baseline = cph.iloc[:len(cph) // 2].std()

        if high_frac > 0.5 and cph_vol_recent < cph_vol_baseline * 0.5:
            alerts.append(MetricFatigueAlert(
                metric_pair=("CPH", "system"),
                correlation=0.0,
                baseline_correlation=0.0,
                correlation_change=0.0,
                alert_type="goodhart",
                severity="high",
                description=f"CPH 持续高位({high_frac:.0%}时间 > {GOODHART_CPH_THRESHOLD})且波动下降，"
                            f"存在 Goodhart 效应风险 / CPH persistently high with decreasing volatility — Goodhart risk",
            ))

    # Check if "total" has become too stable (might indicate the weighting is masking problems)
    if "total" in df.columns and len(df) > 20:
        total = df["total"]
        recent_vol = total.tail(10).std()
        overall_vol = total.std()
        if overall_vol > 0 and recent_vol / overall_vol < 0.2:
            alerts.append(MetricFatigueAlert(
                metric_pair=("total", "system"),
                correlation=0.0,
                baseline_correlation=0.0,
                correlation_change=0.0,
                alert_type="goodhart",
                severity="medium",
                description="综合指数近期波动异常低，可能掩盖子指标问题 / "
                            "Total index volatility suspiciously low — may mask sub-index issues",
            ))

    # ------------------------------------------------------------------
    # 3. Aggregate scores
    # ------------------------------------------------------------------
    redundancy_score = float(np.mean(all_abs_corrs)) if all_abs_corrs else 0.0
    goodhart_alerts = [a for a in alerts if a.alert_type == "goodhart"]
    goodhart_score = min(1.0, len(goodhart_alerts) * 0.3)

    return MetricFatigueReport(
        alerts=alerts,
        correlation_matrix_current=corr_current,
        correlation_matrix_baseline=corr_baseline,
        overall_redundancy_score=round(redundancy_score, 3),
        goodhart_risk_score=round(goodhart_score, 3),
    )
