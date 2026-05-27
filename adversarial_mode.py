# adversarial_mode.py
# ====================================================================
# Adversarial AI Mode  (§7)
# For every conclusion, automatically generates the strongest
# counter-argument.  If the counter-argument is strong enough,
# the conclusion is downgraded or refused.
#
# The adversarial output is ALWAYS retained — never discarded.
# ====================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from epistemic_types import (
    AdversarialResult, ConclusionLevel, EvidenceProfile,
    ModelDisagreementReport, UnknownsReport,
)


# Threshold above which adversarial strength triggers a downgrade
ADVERSARIAL_STRENGTH_DOWNGRADE = 0.6
ADVERSARIAL_STRENGTH_REFUSE = 0.85


def run_adversarial_check(
    conclusion_text: str,
    conclusion_level: ConclusionLevel,
    evidence: EvidenceProfile,
    unknowns: UnknownsReport,
    df: pd.DataFrame,
    signals: Optional[dict] = None,
    disagreement: Optional[ModelDisagreementReport] = None,
) -> AdversarialResult:
    """
    Run a devil's-advocate pass against a proposed conclusion.

    This is a rule-based adversarial engine that looks for structural
    weaknesses.  It does NOT rely on an external LLM — it is
    deterministic and reproducible.

    Parameters
    ----------
    conclusion_text : str
        The proposed conclusion.
    conclusion_level : ConclusionLevel
        Current strength level.
    evidence : EvidenceProfile
        Evidence breakdown.
    unknowns : UnknownsReport
        Known unknowns.
    df : pd.DataFrame
        Working dataset.
    signals : dict, optional
    disagreement : ModelDisagreementReport, optional

    Returns
    -------
    AdversarialResult
    """
    counter_args: List[str] = []
    refuting_evidence: List[str] = []
    strength_factors: List[float] = []

    # ------------------------------------------------------------------
    # 1. Attack evidence weakness
    # ------------------------------------------------------------------
    if evidence.speculation_ratio > 0.4:
        counter_args.append(
            f"结论中 {evidence.speculation_ratio:.0%} 依赖推测，缺乏数据支撑 / "
            f"{evidence.speculation_ratio:.0%} of conclusion is speculation"
        )
        strength_factors.append(evidence.speculation_ratio)

    if evidence.sample_size < 20:
        counter_args.append(
            f"样本量仅 {evidence.sample_size}，不足以支撑统计结论 / "
            f"Sample size ({evidence.sample_size}) too small for statistical confidence"
        )
        strength_factors.append(0.7 if evidence.sample_size < 10 else 0.5)

    if evidence.data_consistency < 0.4:
        counter_args.append(
            f"数据一致性低 ({evidence.data_consistency:.2f})，历史数据存在显著异常 / "
            f"Low data consistency ({evidence.data_consistency:.2f})"
        )
        strength_factors.append(0.5)

    if evidence.confidence_interval_width > 0.5:
        refuting_evidence.append(
            f"置信区间过宽 ({evidence.confidence_interval_width:.2f})，预测精度不可信 / "
            f"Confidence interval too wide — predictions unreliable"
        )
        strength_factors.append(0.6)

    # ------------------------------------------------------------------
    # 2. Attack from unknowns
    # ------------------------------------------------------------------
    high_importance_unknowns = [
        u for u in unknowns.key_assumptions if u.importance > 0.8
    ]
    if high_importance_unknowns:
        counter_args.append(
            f"存在 {len(high_importance_unknowns)} 个高权重未验证假设 / "
            f"{len(high_importance_unknowns)} high-importance unverified assumptions"
        )
        strength_factors.append(0.5 * len(high_importance_unknowns) / max(1, len(unknowns.key_assumptions)))

    if len(unknowns.reversal_triggers) >= 3:
        counter_args.append(
            f"存在 {len(unknowns.reversal_triggers)} 个反转触发条件，结论随时可能翻转 / "
            f"{len(unknowns.reversal_triggers)} reversal triggers identified"
        )
        strength_factors.append(0.55)

    if unknowns.data_gaps:
        refuting_evidence.append(
            f"数据缺口: {'; '.join(g.description[:60] for g in unknowns.data_gaps[:3])} / Data gaps present"
        )
        strength_factors.append(0.3 * min(1.0, len(unknowns.data_gaps) / 3))

    # ------------------------------------------------------------------
    # 3. Attack from model disagreement
    # ------------------------------------------------------------------
    if disagreement and disagreement.disagreement_index > 0.4:
        counter_args.append(
            f"模型间分歧度 {disagreement.disagreement_index:.2f}，无法形成一致观点 / "
            f"Model disagreement index = {disagreement.disagreement_index:.2f}"
        )
        strength_factors.append(disagreement.disagreement_index)

    # ------------------------------------------------------------------
    # 4. Attack from data patterns
    # ------------------------------------------------------------------
    if "AVI" in df.columns and len(df) > 5:
        recent_avi = df["AVI"].tail(5).mean()
        avi_q90 = df["AVI"].quantile(0.9)
        if recent_avi > avi_q90:
            refuting_evidence.append(
                f"波动率处于前10%高位 (AVI={recent_avi:.1f})，任何趋势判断都不稳定 / "
                f"Volatility in top 10% — trend judgment unreliable"
            )
            strength_factors.append(0.55)

    if "CPH" in df.columns and "NQ" in df.columns and len(df) > 0:
        latest_cph = float(df["CPH"].iloc[-1])
        latest_nq = float(df["NQ"].iloc[-1])
        if latest_cph > 70 and latest_nq > 60:
            refuting_evidence.append(
                f"CPH={latest_cph:.1f} 高泡沫 + NQ={latest_nq:.1f} 高创新 同时出现，市场处于非稳态 / "
                f"High bubble + high innovation = unstable regime"
            )
            strength_factors.append(0.5)

    # Signal-level counter-attack
    if signals:
        sig_items = signals.get("signals", {})
        sell_sigs = [k for k, v in sig_items.items() if v.get("signal") == "SELL"]
        buy_sigs = [k for k, v in sig_items.items() if v.get("signal") == "BUY"]

        overall = signals.get("overall", "HOLD")
        if "BUY" in overall and sell_sigs:
            refuting_evidence.append(
                f"结论为买入，但 {', '.join(sell_sigs)} 发出卖出信号 / "
                f"Conclusion is BUY but {', '.join(sell_sigs)} signal SELL"
            )
            strength_factors.append(0.4 * len(sell_sigs) / max(1, len(sig_items)))
        elif "SELL" in overall and buy_sigs:
            refuting_evidence.append(
                f"结论为卖出，但 {', '.join(buy_sigs)} 发出买入信号 / "
                f"Conclusion is SELL but {', '.join(buy_sigs)} signal BUY"
            )
            strength_factors.append(0.4 * len(buy_sigs) / max(1, len(sig_items)))

    # ------------------------------------------------------------------
    # Aggregate adversarial strength
    # ------------------------------------------------------------------
    if strength_factors:
        # Use a soft-max-like aggregation: dominated by strongest factor
        # but boosted by number of factors
        max_factor = max(strength_factors)
        mean_factor = np.mean(strength_factors)
        adversarial_strength = 0.6 * max_factor + 0.3 * mean_factor + 0.1 * min(1.0, len(strength_factors) / 5)
    else:
        adversarial_strength = 0.0

    adversarial_strength = round(min(1.0, adversarial_strength), 3)

    # ------------------------------------------------------------------
    # Downgrade decision
    # ------------------------------------------------------------------
    downgraded = False
    original_level = conclusion_level.value
    new_level = conclusion_level

    if adversarial_strength >= ADVERSARIAL_STRENGTH_REFUSE:
        new_level = ConclusionLevel.REFUSED
        downgraded = True
    elif adversarial_strength >= ADVERSARIAL_STRENGTH_DOWNGRADE:
        downgrade_map = {
            ConclusionLevel.STRONG: ConclusionLevel.MODERATE,
            ConclusionLevel.MODERATE: ConclusionLevel.WEAK,
            ConclusionLevel.WEAK: ConclusionLevel.WEAK,  # can't go lower except refuse
            ConclusionLevel.REFUSED: ConclusionLevel.REFUSED,
        }
        new_level = downgrade_map.get(conclusion_level, ConclusionLevel.WEAK)
        downgraded = (new_level != conclusion_level)

    return AdversarialResult(
        counter_arguments=counter_args,
        refuting_evidence=refuting_evidence,
        adversarial_strength=adversarial_strength,
        conclusion_downgraded=downgraded,
        original_level=original_level,
        downgraded_level=new_level.value if downgraded else None,
    )
