# unknowns_panel.py
# ====================================================================
# Unknowns Panel  (§1)
# Mandatory companion to every AI analysis / prediction / signal.
# Generates structured lists of assumptions, data gaps, and reversal
# triggers based on actual data characteristics.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from epistemic_types import Unknown, UnknownsReport


def generate_unknowns(
    df: pd.DataFrame,
    analysis_type: str = "general",
    signals: Optional[dict] = None,
    predictions: Optional[dict] = None,
) -> UnknownsReport:
    """
    Inspect the data and analysis context to produce an UnknownsReport.

    This function examines ACTUAL data properties — it is not a template
    generator.  Each unknown is grounded in measurable characteristics.

    Parameters
    ----------
    df : pd.DataFrame
        The working dataset (post-index-computation).
    analysis_type : str
        One of "kline", "prediction", "signal", "health", "comparison", "general".
    signals : dict, optional
        Signal output from _compute_signals (if available).
    predictions : dict, optional
        Prediction results (if available).

    Returns
    -------
    UnknownsReport
    """
    assumptions: List[Unknown] = []
    data_gaps: List[Unknown] = []
    reversal_triggers: List[Unknown] = []

    # ------------------------------------------------------------------
    # 1. Data-level inspection
    # ------------------------------------------------------------------
    n_rows = len(df)
    required_cols = ["total", "NQ", "DJ", "CPH", "AVI", "AMI"]
    present_cols = [c for c in required_cols if c in df.columns]
    missing_cols = [c for c in required_cols if c not in df.columns]

    # Small sample assumption
    if n_rows < 30:
        assumptions.append(Unknown(
            description=f"仅有 {n_rows} 条记录，统计推断可靠性低 / Only {n_rows} records — statistical reliability is low",
            category="assumption",
            importance=0.95,
            related_variables=["all"],
        ))

    # Missing columns
    if missing_cols:
        data_gaps.append(Unknown(
            description=f"缺失指标列: {', '.join(missing_cols)} / Missing index columns",
            category="data_gap",
            importance=0.85,
            related_variables=missing_cols,
        ))

    # NaN ratio
    if present_cols:
        nan_ratio = df[present_cols].isna().mean().mean()
        if nan_ratio > 0.05:
            data_gaps.append(Unknown(
                description=f"数据缺失率 {nan_ratio:.1%}，可能扭曲指标计算 / {nan_ratio:.1%} NaN rate may distort indices",
                category="data_gap",
                importance=min(0.9, nan_ratio * 5),
                related_variables=present_cols,
            ))

    # Time gaps
    if "date" in df.columns and len(df) > 1:
        try:
            gaps = df["date"].sort_values().diff().dropna()
            if len(gaps) > 0:
                median_gap = gaps.median().days
                max_gap = gaps.max().days
                if median_gap > 0 and max_gap > median_gap * 3:
                    data_gaps.append(Unknown(
                        description=f"时间序列存在不均匀间隔（最大间隔 {max_gap} 天 vs 中位 {median_gap} 天）/ Uneven time spacing",
                        category="data_gap",
                        importance=0.7,
                        related_variables=["date", "total"],
                    ))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 2. Index-level assumptions
    # ------------------------------------------------------------------
    assumptions.append(Unknown(
        description="综合指数权重(NQ=0.4, DJ=0.35, CPH=0.25)基于经验设定，非实证验证 / Index weights are heuristic, not empirically validated",
        category="assumption",
        importance=0.80,
        related_variables=["total", "NQ", "DJ", "CPH"],
    ))

    if "CPH" in df.columns and "NQ" in df.columns:
        assumptions.append(Unknown(
            description="CPH 跟风泡沫指数假设引用集中度(g)与跟风行为正相关 / CPH assumes citation concentration correlates with herd behaviour",
            category="assumption",
            importance=0.65,
            related_variables=["CPH", "g"],
        ))

    # Stationarity assumption for predictions
    if analysis_type in ("prediction", "signal"):
        assumptions.append(Unknown(
            description="预测假设历史趋势模式在预测窗口内延续 / Predictions assume historical patterns persist",
            category="assumption",
            importance=0.90,
            related_variables=["total"],
        ))

    # ------------------------------------------------------------------
    # 3. Signal-specific unknowns
    # ------------------------------------------------------------------
    if signals:
        sig_items = signals.get("signals", {})
        buy_count = sum(1 for s in sig_items.values() if s.get("signal") == "BUY")
        sell_count = sum(1 for s in sig_items.values() if s.get("signal") == "SELL")

        if buy_count > 0 and sell_count > 0:
            reversal_triggers.append(Unknown(
                description=f"信号内部分歧：{buy_count}个买入 vs {sell_count}个卖出信号 / Mixed signals: {buy_count} BUY vs {sell_count} SELL",
                category="reversal_trigger",
                importance=0.75,
                related_variables=list(sig_items.keys()),
            ))

        confidence = signals.get("confidence", 0.5)
        if confidence < 0.6:
            reversal_triggers.append(Unknown(
                description=f"综合信号置信度仅 {confidence:.0%}，轻微数据变化可能反转结论 / Low confidence ({confidence:.0%}), conclusion fragile",
                category="reversal_trigger",
                importance=0.80,
                related_variables=["total"],
            ))

    # ------------------------------------------------------------------
    # 4. Volatility-based reversal triggers
    # ------------------------------------------------------------------
    if "AVI" in df.columns and len(df) > 5:
        recent_avi = df["AVI"].tail(5).mean()
        if recent_avi > df["AVI"].quantile(0.8):
            reversal_triggers.append(Unknown(
                description=f"近期波动率处于历史高位 (AVI={recent_avi:.1f})，趋势可能突变 / High recent volatility — trend may reverse",
                category="reversal_trigger",
                importance=0.70,
                related_variables=["AVI", "total"],
            ))

    if "CPH" in df.columns and len(df) > 3:
        recent_cph = float(df["CPH"].iloc[-1])
        if recent_cph > 70:
            reversal_triggers.append(Unknown(
                description=f"CPH 泡沫指数 = {recent_cph:.1f}（> 70），存在泡沫破裂风险 / Bubble index high — potential burst",
                category="reversal_trigger",
                importance=0.85,
                related_variables=["CPH", "total"],
            ))

    # ------------------------------------------------------------------
    # 5. Prediction-specific gaps
    # ------------------------------------------------------------------
    if predictions:
        for target, pred in predictions.items():
            if hasattr(pred, "confidence") and pred.confidence < 0.7:
                data_gaps.append(Unknown(
                    description=f"预测目标 {target} 置信度低 ({pred.confidence:.0%}) / Low prediction confidence for {target}",
                    category="data_gap",
                    importance=0.75,
                    related_variables=[target],
                ))

    # Sort by importance
    assumptions.sort(key=lambda u: u.importance, reverse=True)
    data_gaps.sort(key=lambda u: u.importance, reverse=True)
    reversal_triggers.sort(key=lambda u: u.importance, reverse=True)

    return UnknownsReport(
        key_assumptions=assumptions,
        data_gaps=data_gaps,
        reversal_triggers=reversal_triggers,
    )
