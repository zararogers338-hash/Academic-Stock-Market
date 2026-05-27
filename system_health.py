# system_health.py
# ====================================================================
# System Health / Meta-Monitoring Layer  (§10–§16)
#
# Seven self-maintenance capabilities that observe the system's own
# outputs WITHOUT modifying core logic:
#
#   §10 Bug Attribution Minimizer      — locate & classify anomalies
#   §11 Decision Inertia Monitor       — detect stale output patterns
#   §12 Assumption Drift Tracker       — watch for eroding assumptions
#   §13 Silent Failure Detector        — catch "looks OK but says nothing"
#   §14 Meta-Consistency Check         — cross-module contradiction audit
#   §15 Versioned Reasoning Snapshot   — immutable audit trail
#   §16 "No New Feature Needed" Check  — pre-merge self-interrogation
#
# Design constraints:
#   • No new value judgments introduced
#   • Every module can be individually disabled
#   • No module modifies core prediction / signal / index logic
#   • All outputs are typed via epistemic_types.py
# ====================================================================

from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any

from epistemic_types import (
    # Core types
    AnalysisResult, ConclusionLevel, EvidenceProfile,
    UnknownsReport, ModelDisagreementReport, AdversarialResult,
    RefusalReport,
    # New meta types
    AnomalySource, FixUrgency,
    BugAttribution, BugAttributionReport,
    InertiaAlert, InertiaReport,
    AssumptionDrift, AssumptionDriftReport,
    SilentFailureAlert, SilentFailureReport,
    ConsistencyViolation, MetaConsistencyReport,
    ReasoningSnapshot,
    SelfCheckItem, SelfCheckReport,
    SystemHealthReport,
)


# =====================================================================
# §10  Bug Attribution Minimizer
# =====================================================================
# Scans the dataframe and analysis outputs for anomalies, classifies
# their root cause, and suggests minimal repair paths.
# It NEVER auto-repairs — only reports.
# =====================================================================

def scan_bug_attribution(
    df: pd.DataFrame,
    result: Optional[AnalysisResult] = None,
) -> BugAttributionReport:
    """
    Scan for anomalies in data and analysis outputs.
    Classifies each into source category and urgency level.
    """
    attributions: List[BugAttribution] = []

    # --- Data anomaly: NaN explosion ---
    key_cols = [c for c in ["total", "NQ", "DJ", "CPH", "AVI", "AMI"] if c in df.columns]
    if key_cols:
        nan_ratio = df[key_cols].isna().mean().mean()
        if nan_ratio > 0.15:
            attributions.append(BugAttribution(
                description=f"关键列NaN比率 {nan_ratio:.1%} 超过阈值(15%) / "
                            f"NaN ratio {nan_ratio:.1%} exceeds 15% threshold",
                source=AnomalySource.DATA_ANOMALY,
                urgency=FixUrgency.MUST_FIX if nan_ratio > 0.3 else FixUrgency.MONITOR,
                suggested_fix="检查数据源完整性；对缺失值进行插值或回滚至上一完整版本 / "
                              "Check data source; interpolate or rollback to last complete version",
                affected_modules=["indices_calculator", "evidence_strength"],
                numeric_evidence={"nan_ratio": round(nan_ratio, 4)},
            ))

    # --- Data anomaly: extreme outliers ---
    if "total" in df.columns and len(df) > 10:
        total = pd.to_numeric(df["total"], errors="coerce").dropna()
        if len(total) > 10:
            q1, q3 = total.quantile(0.25), total.quantile(0.75)
            iqr = q3 - q1
            outliers = ((total < q1 - 3 * iqr) | (total > q3 + 3 * iqr)).sum()
            if outliers > 0:
                attributions.append(BugAttribution(
                    description=f"检测到 {outliers} 个极端离群值(>3×IQR) / "
                                f"{outliers} extreme outliers detected (>3×IQR)",
                    source=AnomalySource.DATA_ANOMALY,
                    urgency=FixUrgency.MONITOR,
                    suggested_fix="验证离群点是否为真实数据；考虑忽略或Winsorize处理 / "
                                  "Verify if outliers are genuine; consider winsorization",
                    affected_modules=["predictor", "adversarial_mode"],
                    numeric_evidence={"outlier_count": int(outliers), "iqr": round(float(iqr), 4)},
                ))

    # --- Model instability: evidence ratios don't normalise ---
    if result:
        ep = result.evidence_profile
        ratio_sum = ep.data_support_ratio + ep.model_inference_ratio + ep.speculation_ratio
        if abs(ratio_sum - 1.0) > 0.05:
            attributions.append(BugAttribution(
                description=f"证据比率之和 {ratio_sum:.3f} ≠ 1.0 / "
                            f"Evidence ratios sum to {ratio_sum:.3f}, not 1.0",
                source=AnomalySource.MODEL_INSTABILITY,
                urgency=FixUrgency.MUST_FIX,
                suggested_fix="重新运行 evidence_strength.compute_evidence_profile 或检查归一化逻辑 / "
                              "Rerun evidence computation; check normalisation logic",
                affected_modules=["evidence_strength", "unified_output"],
                numeric_evidence={"ratio_sum": round(ratio_sum, 4)},
            ))

        # --- Metric conflict: conclusion level contradicts evidence ---
        if result.conclusion_level == ConclusionLevel.STRONG and ep.speculation_ratio > 0.4:
            attributions.append(BugAttribution(
                description=f"结论等级为STRONG但推测比率 {ep.speculation_ratio:.0%} > 40% / "
                            f"STRONG conclusion with {ep.speculation_ratio:.0%} speculation",
                source=AnomalySource.METRIC_CONFLICT,
                urgency=FixUrgency.MUST_FIX,
                suggested_fix="降低结论等级至MODERATE或以下 / Downgrade conclusion level",
                affected_modules=["unified_output", "adversarial_mode"],
                numeric_evidence={"speculation_ratio": round(ep.speculation_ratio, 3)},
            ))

        # --- Assumption failure: refusal triggered but conclusion not REFUSED ---
        if result.refusal_report and result.conclusion_level != ConclusionLevel.REFUSED:
            attributions.append(BugAttribution(
                description="拒答已触发但结论等级未设为REFUSED / "
                            "Refusal triggered but conclusion level is not REFUSED",
                source=AnomalySource.ASSUMPTION_FAILURE,
                urgency=FixUrgency.MUST_FIX,
                suggested_fix="确保refusal_report触发后conclusion_level设为REFUSED / "
                              "Ensure REFUSED level when refusal is triggered",
                affected_modules=["unified_output"],
            ))

    # --- Data anomaly: monotonic columns (no variation) ---
    for col in key_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) > 5 and series.std() < 1e-10:
            attributions.append(BugAttribution(
                description=f"列 {col} 标准差≈0，实际无信息量 / "
                            f"Column {col} has zero variance — carries no information",
                source=AnomalySource.DATA_ANOMALY,
                urgency=FixUrgency.MONITOR,
                suggested_fix=f"检查 {col} 的数据来源或计算逻辑 / "
                              f"Check data source or computation logic for {col}",
                affected_modules=["indices_calculator"],
                numeric_evidence={"std": 0.0},
            ))

    return BugAttributionReport(attributions=attributions)


# =====================================================================
# §11  Decision Inertia Monitor
# =====================================================================
# Detects when conclusions change but risk levels stay frozen, or
# when the system is slow to react to external data shifts.
# =====================================================================

def scan_decision_inertia(
    df: pd.DataFrame,
    analysis_history: Optional[List[Dict]] = None,
) -> InertiaReport:
    """
    Detect decision inertia by examining data movement vs output stability.

    Parameters
    ----------
    df : pd.DataFrame
        Current dataset.
    analysis_history : list of dict, optional
        Previous AnalysisResult.to_dict() snapshots (if available).
    """
    alerts: List[InertiaAlert] = []
    inertia_scores: List[float] = []

    # --- Check 1: Data is changing but key indices are flat ---
    if "total" in df.columns and len(df) > 10:
        total = pd.to_numeric(df["total"], errors="coerce").dropna()
        if len(total) > 10:
            recent_cv = total.tail(5).std() / (total.tail(5).mean() + 1e-9)
            overall_cv = total.std() / (total.mean() + 1e-9)
            if overall_cv > 0.05 and recent_cv < overall_cv * 0.15:
                alerts.append(InertiaAlert(
                    description="综合指数近期波动率远低于历史水平，系统可能对变化反应迟钝 / "
                                "Recent volatility far below historical — system may be slow to react",
                    inertia_type="slow_reaction",
                    cause="data_stale" if recent_cv < 0.005 else "model_conservative",
                    stale_periods=5,
                    severity="high" if recent_cv < overall_cv * 0.05 else "medium",
                ))
                inertia_scores.append(0.7)

    # --- Check 2: Sub-indices diverging but total stays flat ---
    sub_cols = [c for c in ["NQ", "DJ", "CPH"] if c in df.columns]
    if len(sub_cols) >= 2 and "total" in df.columns and len(df) > 5:
        sub_changes = []
        for c in sub_cols:
            series = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(series) >= 5:
                pct = (series.iloc[-1] - series.iloc[-5]) / (abs(series.iloc[-5]) + 1e-9)
                sub_changes.append(abs(pct))
        total_series = pd.to_numeric(df["total"], errors="coerce").dropna()
        if len(total_series) >= 5:
            total_pct = abs(
                (total_series.iloc[-1] - total_series.iloc[-5]) /
                (abs(total_series.iloc[-5]) + 1e-9)
            )
            avg_sub_change = np.mean(sub_changes) if sub_changes else 0
            if avg_sub_change > 0.05 and total_pct < avg_sub_change * 0.3:
                alerts.append(InertiaAlert(
                    description=f"子指标平均变化 {avg_sub_change:.1%} 但综合指数仅变 {total_pct:.1%}，"
                                f"权重结构可能掩盖真实变化 / "
                                f"Sub-indices moved {avg_sub_change:.1%} but total only {total_pct:.1%}",
                    inertia_type="direction_locked",
                    cause="weight_structure",
                    severity="medium",
                ))
                inertia_scores.append(0.5)

    # --- Check 3: Historical analysis direction never changes (if history available) ---
    if analysis_history and len(analysis_history) >= 3:
        levels = [h.get("conclusion_level", "") for h in analysis_history[-5:]]
        if len(set(levels)) == 1 and len(levels) >= 3:
            alerts.append(InertiaAlert(
                description=f"最近 {len(levels)} 次分析结论等级始终为 {levels[0]}，"
                            f"未随数据变化调整 / "
                            f"Conclusion level stuck at '{levels[0]}' for {len(levels)} analyses",
                inertia_type="risk_level_stale",
                cause="model_conservative",
                stale_periods=len(levels),
                severity="high" if len(levels) >= 5 else "medium",
            ))
            inertia_scores.append(0.8)

    overall = float(np.mean(inertia_scores)) if inertia_scores else 0.0

    return InertiaReport(
        alerts=alerts,
        overall_inertia_score=round(overall, 3),
    )


# =====================================================================
# §12  Assumption Drift Tracker
# =====================================================================
# Evaluates whether the key assumptions that underpin conclusions
# are still supported by current data.
# =====================================================================

def scan_assumption_drift(
    df: pd.DataFrame,
    unknowns: Optional[UnknownsReport] = None,
) -> AssumptionDriftReport:
    """
    Check each recorded assumption against current data reality.
    """
    drifts: List[AssumptionDrift] = []
    n = len(df)

    # --- Assumption: Index weights (NQ=0.4, DJ=0.35, CPH=0.25) are appropriate ---
    if all(c in df.columns for c in ["NQ", "DJ", "CPH", "total"]) and n > 10:
        # Check if any single sub-index dominates total variance
        total_var = df["total"].var()
        if total_var > 0:
            for col, expected_w in [("NQ", 0.40), ("DJ", 0.35), ("CPH", 0.25)]:
                col_corr = df[col].corr(df["total"])
                actual_influence = abs(col_corr) if not np.isnan(col_corr) else 0
                drift_mag = abs(actual_influence - expected_w)
                implicit_fail = drift_mag > 0.25  # big gap between assumed & actual weight
                drifts.append(AssumptionDrift(
                    assumption_description=f"{col} 预设权重 {expected_w:.0%}，实际影响力 {actual_influence:.0%} / "
                                          f"{col} assumed weight {expected_w:.0%}, actual influence {actual_influence:.0%}",
                    original_validity=expected_w,
                    current_validity=round(actual_influence, 3),
                    drift_magnitude=round(drift_mag, 3),
                    conclusion_still_holds=True,  # total index still computes
                    implicit_failure=implicit_fail,
                    related_variables=[col, "total"],
                ))

    # --- Assumption: Historical patterns persist (stationarity) ---
    if "total" in df.columns and n > 20:
        total = pd.to_numeric(df["total"], errors="coerce").dropna()
        if len(total) > 20:
            first_half_mean = total.iloc[:len(total)//2].mean()
            second_half_mean = total.iloc[len(total)//2:].mean()
            shift = abs(second_half_mean - first_half_mean) / (first_half_mean + 1e-9)
            stationarity_ok = shift < 0.3
            drifts.append(AssumptionDrift(
                assumption_description=f"平稳性假设: 前半段均值 {first_half_mean:.2f}, 后半段 {second_half_mean:.2f} "
                                      f"(偏移 {shift:.1%}) / "
                                      f"Stationarity: first-half mean {first_half_mean:.2f} vs "
                                      f"second-half {second_half_mean:.2f} (shift {shift:.1%})",
                original_validity=0.9,
                current_validity=round(max(0, 1.0 - shift * 2), 3),
                drift_magnitude=round(shift, 3),
                conclusion_still_holds=True,
                implicit_failure=not stationarity_ok,
                related_variables=["total"],
            ))

    # --- Assumption: CPH reflects true herd behavior ---
    if "CPH" in df.columns and "NQ" in df.columns and n > 10:
        cph_nq_corr = df["CPH"].corr(df["NQ"])
        # CPH and NQ should generally move independently or inversely
        if not np.isnan(cph_nq_corr) and cph_nq_corr > 0.7:
            drifts.append(AssumptionDrift(
                assumption_description=f"CPH与NQ应相互独立，但当前相关性 {cph_nq_corr:.2f} / "
                                      f"CPH and NQ should be independent, but correlation = {cph_nq_corr:.2f}",
                original_validity=0.8,
                current_validity=round(max(0, 1.0 - cph_nq_corr), 3),
                drift_magnitude=round(abs(cph_nq_corr - 0.0), 3),
                conclusion_still_holds=True,
                implicit_failure=True,
                related_variables=["CPH", "NQ"],
            ))

    implicit_failures = sum(1 for d in drifts if d.implicit_failure)

    return AssumptionDriftReport(
        drifts=drifts,
        implicit_failure_count=implicit_failures,
    )


# =====================================================================
# §13  Silent Failure Detector
# =====================================================================
# Identifies when the system produces output that LOOKS normal but
# carries near-zero information content.
# =====================================================================

def scan_silent_failure(
    df: pd.DataFrame,
    result: Optional[AnalysisResult] = None,
    analysis_history: Optional[List[Dict]] = None,
) -> SilentFailureReport:
    """
    Detect degraded / formalistic output states.
    """
    alerts: List[SilentFailureAlert] = []

    # --- Check 1: Confidence persistently near 0.5 (max entropy) ---
    if result and result.evidence_profile:
        ep = result.evidence_profile
        mid_range = 0.45 < ep.model_consistency < 0.55
        if mid_range and ep.data_stability > 0.3:
            alerts.append(SilentFailureAlert(
                description="模型一致性长期接近0.5(最大熵)，系统可能无法区分方向 / "
                            "Model consistency near 0.5 (max entropy) — system may not distinguish direction",
                failure_type="neutral_drift",
                severity="medium",
                evidence={"model_consistency": round(ep.model_consistency, 3)},
            ))

    # --- Check 2: All indices moving in the same direction (zero information diversity) ---
    sub_cols = [c for c in ["NQ", "DJ", "CPH", "AVI", "AMI"] if c in df.columns]
    if len(sub_cols) >= 4 and len(df) > 5:
        recent_dirs = []
        for c in sub_cols:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(s) >= 5:
                d = s.iloc[-1] - s.iloc[-5]
                recent_dirs.append(np.sign(d))
        if recent_dirs and all(d == recent_dirs[0] for d in recent_dirs) and recent_dirs[0] != 0:
            alerts.append(SilentFailureAlert(
                description=f"全部 {len(recent_dirs)} 个子指标同方向变化，信息多样性为零 / "
                            f"All {len(recent_dirs)} sub-indices moving in same direction — zero diversity",
                failure_type="zero_information_gain",
                severity="medium",
                evidence={"direction": "up" if recent_dirs[0] > 0 else "down", "count": len(recent_dirs)},
            ))

    # --- Check 3: Analysis history shows repeated identical conclusions ---
    if analysis_history and len(analysis_history) >= 3:
        recent_texts = [h.get("conclusion_text", "")[:100] for h in analysis_history[-5:]]
        unique_texts = set(recent_texts)
        if len(unique_texts) <= 1 and len(recent_texts) >= 3:
            alerts.append(SilentFailureAlert(
                description=f"最近 {len(recent_texts)} 次分析结论文本完全相同，输出可能已退化为形式化 / "
                            f"Last {len(recent_texts)} conclusions identical — output may be formalistic",
                failure_type="explanation_repetition",
                severity="high",
                evidence={"unique_conclusions": len(unique_texts)},
            ))

    # --- Check 4: Conclusion is MODERATE with evidence near-neutral ---
    if result:
        if (result.conclusion_level == ConclusionLevel.MODERATE and
                result.evidence_profile.data_support_ratio < 0.35 and
                result.evidence_profile.model_inference_ratio < 0.35):
            alerts.append(SilentFailureAlert(
                description="结论为MODERATE但数据支撑和模型推断均低于35%，"
                            "结论可能只是默认中间值 / "
                            "MODERATE conclusion with both data and model support <35% — "
                            "may be a default fallback",
                failure_type="neutral_drift",
                severity="medium",
                evidence={
                    "data_support": round(result.evidence_profile.data_support_ratio, 3),
                    "model_inference": round(result.evidence_profile.model_inference_ratio, 3),
                },
            ))

    degraded = any(a.severity == "high" for a in alerts) or len(alerts) >= 3

    return SilentFailureReport(alerts=alerts, degraded=degraded)


# =====================================================================
# §14  Meta-Consistency Check
# =====================================================================
# Cross-validates outputs from different modules before final output.
# If structural contradictions exist, blocks strong conclusions.
# =====================================================================

def check_meta_consistency(
    result: AnalysisResult,
    counterfactual_results: Optional[Dict] = None,
) -> MetaConsistencyReport:
    """
    Cross-module consistency audit on a completed AnalysisResult.

    Checks:
    1. Conclusion direction vs evidence strength
    2. Refusal reason vs Unknowns panel content
    3. Counterfactual results vs original conclusion
    4. Adversarial strength vs conclusion level
    """
    violations: List[ConsistencyViolation] = []

    ep = result.evidence_profile

    # --- Check 1: Conclusion vs Evidence Strength ---
    if result.conclusion_level == ConclusionLevel.STRONG:
        if ep.data_support_ratio < 0.3:
            violations.append(ConsistencyViolation(
                description=f"STRONG 结论但数据支撑仅 {ep.data_support_ratio:.0%} / "
                            f"STRONG conclusion with only {ep.data_support_ratio:.0%} data support",
                module_a="unified_output",
                module_b="evidence_strength",
                violation_type="conclusion_evidence_mismatch",
                severity="high",
            ))
        if ep.sample_size < 15:
            violations.append(ConsistencyViolation(
                description=f"STRONG 结论但样本量仅 {ep.sample_size} / "
                            f"STRONG conclusion with only {ep.sample_size} samples",
                module_a="unified_output",
                module_b="evidence_strength",
                violation_type="conclusion_evidence_mismatch",
                severity="high",
            ))

    # --- Check 2: Refusal reasons vs Unknowns ---
    if result.refusal_report and result.unknowns:
        refusal_reason = result.refusal_report.reason.value
        unknowns = result.unknowns

        # If refusal is for insufficient_data but unknowns lists no data gaps
        if refusal_reason == "insufficient_data" and len(unknowns.data_gaps) == 0:
            violations.append(ConsistencyViolation(
                description="拒答原因为数据不足，但Unknowns面板未列出数据缺口 / "
                            "Refusal cites insufficient data but Unknowns shows no data gaps",
                module_a="refusal_engine",
                module_b="unknowns_panel",
                violation_type="refusal_unknowns_mismatch",
                severity="medium",
            ))

        # If refusal is for model_disagreement but disagreement index is low
        if (refusal_reason == "model_disagreement" and
                result.model_disagreement and
                result.model_disagreement.disagreement_index < 0.5):
            violations.append(ConsistencyViolation(
                description=f"拒答原因为模型分歧，但分歧度仅 {result.model_disagreement.disagreement_index:.2f} / "
                            f"Refusal cites model disagreement but index is only "
                            f"{result.model_disagreement.disagreement_index:.2f}",
                module_a="refusal_engine",
                module_b="model_disagreement",
                violation_type="refusal_unknowns_mismatch",
                severity="high",
            ))

    # --- Check 3: Adversarial strength vs conclusion level ---
    if result.adversarial_summary:
        adv = result.adversarial_summary
        if adv.adversarial_strength > 0.7 and result.conclusion_level == ConclusionLevel.STRONG:
            violations.append(ConsistencyViolation(
                description=f"反对者强度 {adv.adversarial_strength:.2f} 但结论仍为STRONG / "
                            f"Adversarial strength {adv.adversarial_strength:.2f} but conclusion still STRONG",
                module_a="adversarial_mode",
                module_b="unified_output",
                violation_type="structural_conflict",
                severity="high",
            ))

    # --- Check 4: Counterfactual contradiction ---
    if counterfactual_results and isinstance(counterfactual_results, dict):
        cf_dir = counterfactual_results.get("direction")
        if cf_dir and result.conclusion_level in (ConclusionLevel.STRONG, ConclusionLevel.MODERATE):
            conclusion_text_lower = result.conclusion_text.lower()
            # Simple heuristic: check if counterfactual reverses the conclusion
            is_bullish_conclusion = any(w in conclusion_text_lower for w in ["buy", "bullish", "买入", "上升", "看涨"])
            is_bearish_cf = cf_dir in ("bearish", "down", "下降")
            if is_bullish_conclusion and is_bearish_cf:
                violations.append(ConsistencyViolation(
                    description="反事实分析方向与原始结论相反 / "
                                "Counterfactual direction contradicts original conclusion",
                    module_a="unified_output",
                    module_b="counterfactual_engine",
                    violation_type="counterfactual_contradiction",
                    severity="high",
                ))

    # Determine if strong conclusion should be blocked
    high_severity_count = sum(1 for v in violations if v.severity == "high")
    block_strong = high_severity_count >= 2

    return MetaConsistencyReport(
        violations=violations,
        strong_conclusion_blocked=block_strong,
    )


# =====================================================================
# §15  Versioned Reasoning Snapshot
# =====================================================================
# Creates an immutable record of the full analysis state.
# For post-hoc audit ONLY — never participates in live inference.
# =====================================================================

def create_reasoning_snapshot(
    df: pd.DataFrame,
    result: AnalysisResult,
    meta_consistency: Optional[MetaConsistencyReport] = None,
) -> ReasoningSnapshot:
    """
    Capture a complete snapshot of an analysis run.
    """
    # Hash the input data for identity tracking
    data_bytes = pd.util.hash_pandas_object(df).values.tobytes()
    data_hash = hashlib.sha256(data_bytes).hexdigest()[:16]

    ep = result.evidence_profile

    return ReasoningSnapshot(
        trace_id=result.trace_id,
        data_hash=data_hash,
        data_rows=len(df),
        data_columns=list(df.columns),
        conclusion_level=result.conclusion_level.value,
        evidence_summary={
            "data_support": round(ep.data_support_ratio, 3),
            "model_inference": round(ep.model_inference_ratio, 3),
            "speculation": round(ep.speculation_ratio, 3),
            "sample_size": ep.sample_size,
        },
        disagreement_index=(
            result.model_disagreement.disagreement_index
            if result.model_disagreement else 0.0
        ),
        adversarial_strength=(
            result.adversarial_summary.adversarial_strength
            if result.adversarial_summary else 0.0
        ),
        refusal_triggered=result.refusal_report is not None,
        meta_consistency_violations=(
            len(meta_consistency.violations) if meta_consistency else 0
        ),
    )


# =====================================================================
# §16  "No New Feature Needed" Self-Check
# =====================================================================
# Pre-merge gate: ensures new capabilities don't duplicate existing
# modules, introduce value biases, or suppress uncertainty awareness.
# =====================================================================

def run_self_check(
    module_name: str = "",
    module_description: str = "",
    existing_modules: Optional[List[str]] = None,
) -> SelfCheckReport:
    """
    Self-interrogation checklist for proposed new features.

    Parameters
    ----------
    module_name : str
        Name of the proposed new module.
    module_description : str
        Short description of what it does.
    existing_modules : list of str, optional
        Names of modules already in the system.
    """
    if existing_modules is None:
        existing_modules = [
            "unknowns_panel", "evidence_strength", "model_disagreement",
            "time_rewind", "system_fragility", "metric_fatigue",
            "adversarial_mode", "refusal_engine", "unified_output",
            "bug_attribution", "decision_inertia", "assumption_drift",
            "silent_failure", "meta_consistency", "reasoning_snapshot",
        ]

    items: List[SelfCheckItem] = []
    merge_allowed = True

    # Q1: Is this a duplicate?
    name_lower = module_name.lower()
    desc_lower = module_description.lower()
    overlap_keywords = {
        "unknowns_panel": ["unknown", "assumption", "gap", "不确定"],
        "evidence_strength": ["evidence", "strength", "proof", "证据"],
        "adversarial_mode": ["adversarial", "counter", "devil", "反对"],
        "refusal_engine": ["refusal", "refuse", "decline", "拒答"],
        "metric_fatigue": ["fatigue", "correlation", "redundancy", "疲劳"],
    }
    duplicate_hits = []
    for mod, keywords in overlap_keywords.items():
        if any(kw in desc_lower or kw in name_lower for kw in keywords):
            duplicate_hits.append(mod)

    is_duplicate = len(duplicate_hits) > 0
    items.append(SelfCheckItem(
        question="新增能力是否只是重复现有模块？/ Does this duplicate existing modules?",
        answer=is_duplicate,
        explanation=f"与 {', '.join(duplicate_hits)} 功能重叠" if is_duplicate else "无重叠",
    ))
    if is_duplicate:
        merge_allowed = False

    # Q2: Does it introduce value bias?
    bias_keywords = ["should", "better", "worse", "prefer", "recommend",
                     "应该", "更好", "更差", "建议", "推荐"]
    has_bias = any(kw in desc_lower for kw in bias_keywords)
    items.append(SelfCheckItem(
        question="是否引入新的价值倾向或隐性判断？/ Does it introduce value bias?",
        answer=has_bias,
        explanation="描述中包含主观判断关键词" if has_bias else "无价值倾向",
    ))
    if has_bias:
        merge_allowed = False

    # Q3: Does it make "I don't know" harder?
    suppress_keywords = ["always answer", "never refuse", "force conclusion",
                         "必须回答", "不许拒答", "强制结论"]
    suppresses_uncertainty = any(kw in desc_lower for kw in suppress_keywords)
    items.append(SelfCheckItem(
        question='是否让系统更难承认"不知道"？/ Does it make "I don\'t know" harder?',
        answer=suppresses_uncertainty,
        explanation="可能压制不确定性表达" if suppresses_uncertainty else "不影响不确定性",
    ))
    if suppresses_uncertainty:
        merge_allowed = False

    return SelfCheckReport(items=items, merge_allowed=merge_allowed)


# =====================================================================
# Master Orchestrator: Full System Health Scan
# =====================================================================

def run_full_system_health(
    df: pd.DataFrame,
    result: Optional[AnalysisResult] = None,
    analysis_history: Optional[List[Dict]] = None,
    counterfactual_results: Optional[Dict] = None,
    enabled_modules: Optional[Dict[str, bool]] = None,
) -> SystemHealthReport:
    """
    Run all meta-monitoring modules and return a unified report.

    Every module can be individually disabled via enabled_modules dict.
    Default: all enabled.

    Parameters
    ----------
    df : pd.DataFrame
    result : AnalysisResult, optional
    analysis_history : list of dict, optional
    counterfactual_results : dict, optional
    enabled_modules : dict, optional
        Keys: "bug_attribution", "inertia", "assumption_drift",
              "silent_failure", "meta_consistency", "snapshot"
    """
    if enabled_modules is None:
        enabled_modules = {}

    def _is_enabled(name: str) -> bool:
        return enabled_modules.get(name, True)

    report = SystemHealthReport()

    # §10 Bug Attribution
    if _is_enabled("bug_attribution"):
        try:
            report.bug_attribution = scan_bug_attribution(df, result)
        except Exception:
            pass

    # §11 Decision Inertia
    if _is_enabled("inertia"):
        try:
            report.inertia = scan_decision_inertia(df, analysis_history)
        except Exception:
            pass

    # §12 Assumption Drift
    if _is_enabled("assumption_drift"):
        try:
            unknowns = result.unknowns if result else None
            report.assumption_drift = scan_assumption_drift(df, unknowns)
        except Exception:
            pass

    # §13 Silent Failure
    if _is_enabled("silent_failure"):
        try:
            report.silent_failure = scan_silent_failure(df, result, analysis_history)
        except Exception:
            pass

    # §14 Meta-Consistency
    if _is_enabled("meta_consistency") and result:
        try:
            report.meta_consistency = check_meta_consistency(result, counterfactual_results)
        except Exception:
            pass

    # §15 Reasoning Snapshot
    if _is_enabled("snapshot") and result:
        try:
            report.snapshot = create_reasoning_snapshot(df, result, report.meta_consistency)
        except Exception:
            pass

    return report


def describe_disabled_impact(module_name: str) -> str:
    """
    Explain what happens when a specific module is disabled.
    Required by spec: every module must be able to state
    'what changes if I'm turned off'.
    """
    impacts = {
        "bug_attribution":
            "系统将不会自动检测数值异常的根因类别，异常可能被忽略 / "
            "Anomaly root-cause classification disabled; issues may go unnoticed",
        "inertia":
            "系统将不会检测输出结论的惯性滞后现象 / "
            "Decision inertia detection disabled; stale conclusions may persist",
        "assumption_drift":
            "系统将不会追踪核心假设是否已被数据侵蚀 / "
            "Assumption validity tracking disabled; conclusions may rest on eroded foundations",
        "silent_failure":
            "系统将不会识别'看似正常但信息增量为零'的退化输出 / "
            "Silent failure detection disabled; formalistic outputs won't be flagged",
        "meta_consistency":
            "系统将不会进行跨模块一致性审计，结构性矛盾可能进入最终输出 / "
            "Cross-module consistency audit disabled; contradictions may reach final output",
        "snapshot":
            "系统将不会生成推理快照，事后复盘和责任追溯不可用 / "
            "Reasoning snapshots disabled; post-hoc audit trail unavailable",
    }
    return impacts.get(module_name,
                       f"未知模块 {module_name} / Unknown module {module_name}")
