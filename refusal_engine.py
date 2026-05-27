# refusal_engine.py
# ====================================================================
# Refusal With Reason  (§8)
# When the system determines it SHOULD NOT give a conclusion,
# it emits a structured RefusalReport explaining exactly why.
#
# Refusal is a VALID system output — it enters logs and exports.
# ====================================================================

from __future__ import annotations

from typing import List, Optional

from epistemic_types import (
    RefusalReport, RefusalReason, ConclusionLevel,
    EvidenceProfile, UnknownsReport, ModelDisagreementReport,
    AdversarialResult,
)


def check_refusal(
    evidence: EvidenceProfile,
    unknowns: UnknownsReport,
    adversarial: Optional[AdversarialResult] = None,
    disagreement: Optional[ModelDisagreementReport] = None,
    proposed_level: ConclusionLevel = ConclusionLevel.MODERATE,
) -> Optional[RefusalReport]:
    """
    Evaluate whether the system should refuse to give a conclusion.

    Returns None if answering is acceptable.
    Returns a RefusalReport if answering should be refused.

    Parameters
    ----------
    evidence : EvidenceProfile
    unknowns : UnknownsReport
    adversarial : AdversarialResult, optional
    disagreement : ModelDisagreementReport, optional
    proposed_level : ConclusionLevel

    Returns
    -------
    RefusalReport or None
    """
    # ------------------------------------------------------------------
    # Rule 1: Insufficient data
    # ------------------------------------------------------------------
    if evidence.sample_size < 5:
        return RefusalReport(
            reason=RefusalReason.INSUFFICIENT_DATA,
            explanation=f"仅有 {evidence.sample_size} 条数据，无法进行可靠分析 / "
                        f"Only {evidence.sample_size} data points — analysis unreliable",
            missing_conditions=[
                "至少需要 10 条以上数据记录 / At least 10 data records required",
                "数据需覆盖完整的分析周期 / Data must cover a full analysis period",
            ],
            can_reevaluate_when="补充更多数据后重新分析 / Re-analyse after adding more data",
            triggered_by="evidence.sample_size < 5",
        )

    # ------------------------------------------------------------------
    # Rule 2: Excessive speculation
    # ------------------------------------------------------------------
    if evidence.speculation_ratio > 0.6:
        return RefusalReport(
            reason=RefusalReason.INSUFFICIENT_EVIDENCE,
            explanation=f"结论中 {evidence.speculation_ratio:.0%} 为推测成分，不符合可审计标准 / "
                        f"{evidence.speculation_ratio:.0%} speculation — exceeds audit threshold",
            missing_conditions=[
                "需要更多直接数据支撑 / More direct data support needed",
                "降低推测比例至 40% 以下 / Reduce speculation below 40%",
            ],
            can_reevaluate_when="获取更多相关数据或使用更严格的模型 / Get more data or use stricter models",
            triggered_by="evidence.speculation_ratio > 0.6",
        )

    # ------------------------------------------------------------------
    # Rule 3: Model disagreement too high
    # ------------------------------------------------------------------
    if disagreement and disagreement.disagreement_index > 0.8:
        opinions_summary = ", ".join(
            f"{o.model_name}={o.direction}" for o in disagreement.opinions[:5]
        )
        return RefusalReport(
            reason=RefusalReason.MODEL_DISAGREEMENT,
            explanation=f"模型间分歧度 {disagreement.disagreement_index:.2f} 超过安全阈值。"
                        f"各模型意见: {opinions_summary} / "
                        f"Model disagreement ({disagreement.disagreement_index:.2f}) exceeds safety threshold",
            missing_conditions=[
                "需要更多模型达成一致方向 / Need more models to agree on direction",
                "降低分歧度至 0.6 以下 / Reduce disagreement below 0.6",
            ],
            can_reevaluate_when="模型输入数据更新后，或引入额外模型校准 / After data update or additional model calibration",
            triggered_by="disagreement.disagreement_index > 0.8",
        )

    # ------------------------------------------------------------------
    # Rule 4: Adversarial override
    # ------------------------------------------------------------------
    if adversarial and adversarial.adversarial_strength >= 0.85:
        return RefusalReport(
            reason=RefusalReason.ADVERSARIAL_OVERRIDE,
            explanation=f"反对者检测强度 {adversarial.adversarial_strength:.2f}，"
                        f"存在 {len(adversarial.counter_arguments)} 个强反对论点。"
                        f"系统选择保守拒答 / "
                        f"Adversarial strength {adversarial.adversarial_strength:.2f} — system refuses for safety",
            missing_conditions=[
                f"需要解决以下反对论点: {'; '.join(adversarial.counter_arguments[:3])}",
            ],
            can_reevaluate_when="解决主要反对论点后 / After addressing key counter-arguments",
            triggered_by="adversarial.strength >= 0.85",
        )

    # ------------------------------------------------------------------
    # Rule 5: Unclear causality (excessive unknowns)
    # ------------------------------------------------------------------
    critical_unknowns = [
        u for u in unknowns.key_assumptions if u.importance > 0.9
    ]
    if len(critical_unknowns) >= 3:
        return RefusalReport(
            reason=RefusalReason.UNCLEAR_CAUSALITY,
            explanation=f"存在 {len(critical_unknowns)} 个关键未验证假设（重要性 > 0.9），"
                        f"因果链不明确 / "
                        f"{len(critical_unknowns)} critical unverified assumptions — causal chain unclear",
            missing_conditions=[
                f"验证假设: {u.description[:60]}" for u in critical_unknowns[:3]
            ],
            can_reevaluate_when="验证关键假设后 / After validating key assumptions",
            triggered_by="len(critical_unknowns) >= 3",
        )

    # ------------------------------------------------------------------
    # Rule 6: Data quality too poor
    # ------------------------------------------------------------------
    if evidence.data_consistency < 0.2 and evidence.data_stability < 0.2:
        return RefusalReport(
            reason=RefusalReason.INSUFFICIENT_DATA,
            explanation=f"数据一致性 ({evidence.data_consistency:.2f}) 和稳定性 ({evidence.data_stability:.2f}) "
                        f"均极低，数据质量不足以支撑任何结论 / "
                        f"Data consistency and stability both critically low",
            missing_conditions=[
                "清洗并补充高质量数据 / Clean and supplement with higher quality data",
                "检查数据采集流程 / Review data collection pipeline",
            ],
            can_reevaluate_when="数据质量改善后 / After data quality improvement",
            triggered_by="data_consistency < 0.2 and data_stability < 0.2",
        )

    return None  # No refusal triggered


def build_refusal_conclusion(refusal: RefusalReport) -> str:
    """
    Format a refusal into a human-readable conclusion text.
    """
    lines = [
        f"⛔ 系统拒答 / System Refused to Answer",
        f"",
        f"原因类型 / Reason: {refusal.reason.value}",
        f"说明 / Explanation: {refusal.explanation}",
        f"",
        f"需要满足以下条件才能重新评估 / Conditions to re-evaluate:",
    ]
    for i, cond in enumerate(refusal.missing_conditions, 1):
        lines.append(f"  {i}. {cond}")
    if refusal.can_reevaluate_when:
        lines.append(f"")
        lines.append(f"可重新评估时间 / Re-evaluate when: {refusal.can_reevaluate_when}")
    return "\n".join(lines)
