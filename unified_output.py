# unified_output.py
# ====================================================================
# Unified Output Orchestrator  (§9)
# Every analysis path in the system MUST flow through this module.
# It assembles the canonical AnalysisResult by calling every
# epistemic sub-module in the correct order.
# ====================================================================

from __future__ import annotations

import json
import pandas as pd
from typing import Dict, List, Optional

from epistemic_types import (
    AnalysisResult, ConclusionLevel, EvidenceProfile,
    UnknownsReport, ModelDisagreementReport, AdversarialResult,
    RefusalReport, MetaConsistencyReport,
)
from unknowns_panel import generate_unknowns
from evidence_strength import compute_evidence_profile
from model_disagreement import compute_disagreement_from_signals
from adversarial_mode import run_adversarial_check
from refusal_engine import check_refusal, build_refusal_conclusion


def _run_meta_consistency_check(result: AnalysisResult) -> MetaConsistencyReport:
    """
    §14 Meta-Consistency Check — run after AnalysisResult is assembled.
    If structural contradictions are found, may block strong conclusions.
    Imported lazily to avoid circular deps.
    """
    try:
        from system_health import check_meta_consistency
        return check_meta_consistency(result)
    except Exception:
        return MetaConsistencyReport()


def _infer_conclusion_level(signals: Optional[dict], evidence: EvidenceProfile) -> ConclusionLevel:
    """
    Infer an initial conclusion level from signal confidence and evidence quality.
    """
    if signals is None:
        return ConclusionLevel.WEAK

    confidence = signals.get("confidence", 0.5)
    data_strength = evidence.data_support_ratio + evidence.model_inference_ratio

    if confidence > 0.75 and data_strength > 0.7:
        return ConclusionLevel.STRONG
    elif confidence > 0.55 and data_strength > 0.5:
        return ConclusionLevel.MODERATE
    else:
        return ConclusionLevel.WEAK


def produce_analysis_result(
    df: pd.DataFrame,
    conclusion_text: str,
    analysis_type: str = "general",
    target_field: str = "",
    signals: Optional[dict] = None,
    predictions: Optional[dict] = None,
    forced_conclusion_level: Optional[ConclusionLevel] = None,
    disagreement_threshold: float = 0.6,
) -> AnalysisResult:
    """
    Master orchestrator: run every epistemic check and assemble the result.

    Call Chain
    ----------
    1. generate_unknowns        → UnknownsReport
    2. compute_evidence_profile  → EvidenceProfile
    3. compute_disagreement      → ModelDisagreementReport
    4. run_adversarial_check     → AdversarialResult
    5. check_refusal             → RefusalReport (or None)
    6. Assemble AnalysisResult

    Parameters
    ----------
    df : pd.DataFrame
    conclusion_text : str
        The AI/model's raw conclusion text.
    analysis_type : str
    target_field : str
    signals : dict, optional
    predictions : dict, optional
    forced_conclusion_level : ConclusionLevel, optional
    disagreement_threshold : float

    Returns
    -------
    AnalysisResult
    """
    # § 1: Unknowns
    unknowns = generate_unknowns(df, analysis_type, signals, predictions)

    # § 2: Evidence
    evidence = compute_evidence_profile(
        df, analysis_type,
        target_col=target_field or "total",
        predictions=predictions,
        signals=signals,
    )

    # § 3: Model Disagreement
    disagreement = None
    if signals:
        disagreement = compute_disagreement_from_signals(signals, disagreement_threshold)

    # Determine initial conclusion level
    if forced_conclusion_level is not None:
        level = forced_conclusion_level
    else:
        level = _infer_conclusion_level(signals, evidence)

    # If disagreement blocks strong conclusions, cap the level
    if disagreement and not disagreement.strong_conclusion_allowed:
        if level == ConclusionLevel.STRONG:
            level = ConclusionLevel.MODERATE

    # § 7: Adversarial check
    adversarial = run_adversarial_check(
        conclusion_text=conclusion_text,
        conclusion_level=level,
        evidence=evidence,
        unknowns=unknowns,
        df=df,
        signals=signals,
        disagreement=disagreement,
    )

    # Apply adversarial downgrade
    if adversarial.conclusion_downgraded and adversarial.downgraded_level:
        level = ConclusionLevel(adversarial.downgraded_level)

    # § 8: Refusal check
    refusal = check_refusal(
        evidence=evidence,
        unknowns=unknowns,
        adversarial=adversarial,
        disagreement=disagreement,
        proposed_level=level,
    )

    if refusal is not None:
        level = ConclusionLevel.REFUSED
        conclusion_text = build_refusal_conclusion(refusal)

    # Assemble the result
    analysis_result = AnalysisResult(
        conclusion_text=conclusion_text,
        conclusion_level=level,
        evidence_profile=evidence,
        unknowns=unknowns,
        model_disagreement=disagreement,
        adversarial_summary=adversarial,
        refusal_report=refusal,
        analysis_type=analysis_type,
        target_field=target_field or "total",
    )

    # §14 Meta-Consistency Check (post-assembly gate)
    # If structural contradictions are found, downgrade STRONG → MODERATE
    if level != ConclusionLevel.REFUSED:
        try:
            mc = _run_meta_consistency_check(analysis_result)
            if mc.strong_conclusion_blocked and analysis_result.conclusion_level == ConclusionLevel.STRONG:
                analysis_result.conclusion_level = ConclusionLevel.MODERATE
        except Exception:
            pass  # meta-check failure must not break core pipeline

    return analysis_result


def export_analysis_result(result: AnalysisResult, format: str = "json") -> str:
    """
    Serialize an AnalysisResult for logging / export.

    Parameters
    ----------
    result : AnalysisResult
    format : str
        "json" or "markdown"

    Returns
    -------
    str
    """
    if format == "json":
        return result.to_json(indent=2)

    # Markdown format
    lines = [
        f"# 分析结果 / Analysis Result",
        f"",
        f"**Trace ID**: `{result.trace_id}`",
        f"**时间**: {result.timestamp}",
        f"**分析类型**: {result.analysis_type}",
        f"**目标字段**: {result.target_field}",
        f"",
        f"## 结论 / Conclusion",
        f"**等级**: {result.conclusion_level.value}",
        f"",
        f"{result.conclusion_text}",
        f"",
        f"## 证据强度 / Evidence Profile",
        f"- 数据支撑: {result.evidence_profile.data_support_ratio:.1%}",
        f"- 模型推断: {result.evidence_profile.model_inference_ratio:.1%}",
        f"- 推测成分: {result.evidence_profile.speculation_ratio:.1%}",
        f"- 样本量: {result.evidence_profile.sample_size}",
        f"- 数据稳定性: {result.evidence_profile.data_stability:.2f}",
        f"- 数据一致性: {result.evidence_profile.data_consistency:.2f}",
        f"- 模型一致性: {result.evidence_profile.model_consistency:.2f}",
        f"",
        f"## 不确定性 / Unknowns ({result.unknowns.total_count} items)",
    ]

    if result.unknowns.key_assumptions:
        lines.append(f"### 关键假设 ({len(result.unknowns.key_assumptions)})")
        for u in result.unknowns.key_assumptions:
            lines.append(f"- [{u.importance:.0%}] {u.description}")

    if result.unknowns.data_gaps:
        lines.append(f"### 数据缺口 ({len(result.unknowns.data_gaps)})")
        for u in result.unknowns.data_gaps:
            lines.append(f"- [{u.importance:.0%}] {u.description}")

    if result.unknowns.reversal_triggers:
        lines.append(f"### 反转触发 ({len(result.unknowns.reversal_triggers)})")
        for u in result.unknowns.reversal_triggers:
            lines.append(f"- [{u.importance:.0%}] {u.description}")

    if result.model_disagreement:
        md = result.model_disagreement
        lines.append(f"")
        lines.append(f"## 模型分歧 / Model Disagreement")
        lines.append(f"- 分歧度: {md.disagreement_index:.2f}")
        lines.append(f"- 共识方向: {md.consensus_direction or 'None'}")
        lines.append(f"- 允许强结论: {'是' if md.strong_conclusion_allowed else '否'}")
        for o in md.opinions:
            lines.append(f"  - {o.model_name}: {o.direction} (strength={o.strength:.2f})")

    if result.adversarial_summary:
        adv = result.adversarial_summary
        lines.append(f"")
        lines.append(f"## 反对者分析 / Adversarial Check")
        lines.append(f"- 反对强度: {adv.adversarial_strength:.2f}")
        lines.append(f"- 结论降级: {'是' if adv.conclusion_downgraded else '否'}")
        if adv.counter_arguments:
            lines.append(f"### 反对论点")
            for ca in adv.counter_arguments:
                lines.append(f"- {ca}")
        if adv.refuting_evidence:
            lines.append(f"### 反驳证据")
            for re_ in adv.refuting_evidence:
                lines.append(f"- {re_}")

    if result.refusal_report:
        rf = result.refusal_report
        lines.append(f"")
        lines.append(f"## 拒答报告 / Refusal Report")
        lines.append(f"- 原因: {rf.reason.value}")
        lines.append(f"- 说明: {rf.explanation}")
        lines.append(f"- 重新评估条件: {rf.can_reevaluate_when}")

    return "\n".join(lines)
