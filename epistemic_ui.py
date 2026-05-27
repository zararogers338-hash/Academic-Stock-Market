# epistemic_ui.py
# ====================================================================
# Streamlit UI components for the Epistemic Integrity Layer.
# Renders Unknowns, Evidence, Disagreement, Adversarial, Refusal,
# Blind Test, Fragility, and Metric Fatigue panels.
# ====================================================================

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional

from epistemic_types import (
    AnalysisResult, ConclusionLevel, EvidenceProfile,
    UnknownsReport, ModelDisagreementReport, AdversarialResult,
    RefusalReport, BlindTestSuite, FragilityMap, MetricFatigueReport,
    SystemHealthReport, BugAttributionReport, InertiaReport,
    AssumptionDriftReport, SilentFailureReport, MetaConsistencyReport,
    ReasoningSnapshot, SelfCheckReport,
)


# ==================== Colour scheme ====================
_LEVEL_COLORS = {
    "strong": "#10b981",
    "moderate": "#f59e0b",
    "weak": "#ef4444",
    "refused": "#6b7280",
}

_LEVEL_EMOJI = {
    "strong": "🟢",
    "moderate": "🟡",
    "weak": "🔴",
    "refused": "⛔",
}


# ==================== §9 Unified Result Panel ====================

def render_analysis_result(result: AnalysisResult, expanded: bool = True):
    """Render the full AnalysisResult in a structured Streamlit panel."""
    level_val = result.conclusion_level.value
    color = _LEVEL_COLORS.get(level_val, "#6b7280")
    emoji = _LEVEL_EMOJI.get(level_val, "❓")

    st.markdown(f"""<div style="border-left: 4px solid {color}; padding: 0.8rem 1rem;
        background: rgba(0,0,0,0.15); border-radius: 0 8px 8px 0; margin: 0.5rem 0;">
        <span style="font-size:1.3em">{emoji}</span>
        <b>结论等级 / Conclusion Level:</b>
        <span style="color:{color}; font-weight:bold; font-size:1.1em">{level_val.upper()}</span>
        &nbsp;|&nbsp; <code>{result.trace_id}</code>
    </div>""", unsafe_allow_html=True)

    # Evidence gauge
    render_evidence_profile(result.evidence_profile)

    # Unknowns
    render_unknowns(result.unknowns)

    # Model disagreement
    if result.model_disagreement:
        render_model_disagreement(result.model_disagreement)

    # Adversarial
    if result.adversarial_summary:
        render_adversarial(result.adversarial_summary)

    # Refusal
    if result.refusal_report:
        render_refusal(result.refusal_report)


# ==================== §1 Unknowns Panel ====================

def render_unknowns(unknowns: UnknownsReport):
    """Render the Unknowns Panel."""
    with st.expander(f"🔍 不确定性面板 / Unknowns Panel ({unknowns.total_count} items)", expanded=False):
        if unknowns.key_assumptions:
            st.markdown("#### ⚠️ 关键假设 / Key Assumptions")
            for u in unknowns.key_assumptions:
                bar_width = int(u.importance * 100)
                st.markdown(f"""<div style="margin:4px 0">
                    <div style="display:flex; align-items:center; gap:8px">
                        <div style="width:60px; text-align:right; font-size:0.8em; color:#f59e0b">{u.importance:.0%}</div>
                        <div style="flex:1; background:#333; border-radius:4px; height:8px">
                            <div style="width:{bar_width}%; background:#f59e0b; height:8px; border-radius:4px"></div>
                        </div>
                    </div>
                    <div style="font-size:0.85em; margin-left:68px; color:#ccc">{u.description}</div>
                </div>""", unsafe_allow_html=True)

        if unknowns.data_gaps:
            st.markdown("#### 📭 数据缺口 / Data Gaps")
            for u in unknowns.data_gaps:
                st.markdown(f"- **[{u.importance:.0%}]** {u.description}")

        if unknowns.reversal_triggers:
            st.markdown("#### 🔄 反转触发条件 / Reversal Triggers")
            for u in unknowns.reversal_triggers:
                st.markdown(f"- **[{u.importance:.0%}]** {u.description}")


# ==================== §2 Evidence Profile ====================

def render_evidence_profile(ep: EvidenceProfile):
    """Render evidence strength as a stacked bar + metrics."""
    with st.expander("📊 证据强度 / Evidence Strength", expanded=False):
        cols = st.columns(3)
        cols[0].metric("数据支撑", f"{ep.data_support_ratio:.0%}")
        cols[1].metric("模型推断", f"{ep.model_inference_ratio:.0%}")
        cols[2].metric("推测成分", f"{ep.speculation_ratio:.0%}")

        # Stacked bar
        fig = go.Figure(go.Bar(
            y=["Evidence"],
            x=[ep.data_support_ratio],
            name="数据支撑 / Data",
            orientation="h",
            marker_color="#10b981",
            text=[f"{ep.data_support_ratio:.0%}"],
            textposition="inside",
        ))
        fig.add_trace(go.Bar(
            y=["Evidence"],
            x=[ep.model_inference_ratio],
            name="模型推断 / Model",
            orientation="h",
            marker_color="#6366f1",
            text=[f"{ep.model_inference_ratio:.0%}"],
            textposition="inside",
        ))
        fig.add_trace(go.Bar(
            y=["Evidence"],
            x=[ep.speculation_ratio],
            name="推测 / Speculation",
            orientation="h",
            marker_color="#ef4444",
            text=[f"{ep.speculation_ratio:.0%}"],
            textposition="inside",
        ))
        fig.update_layout(
            barmode="stack", height=80, margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=True, legend=dict(orientation="h", y=-0.3),
            xaxis=dict(range=[0, 1], showticklabels=False, showgrid=False),
            yaxis=dict(showticklabels=False),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Detail metrics
        mc = st.columns(4)
        mc[0].metric("样本量", ep.sample_size)
        mc[1].metric("数据稳定性", f"{ep.data_stability:.2f}")
        mc[2].metric("数据一致性", f"{ep.data_consistency:.2f}")
        mc[3].metric("模型一致性", f"{ep.model_consistency:.2f}")


# ==================== §3 Model Disagreement Radar ====================

def render_model_disagreement(md: ModelDisagreementReport):
    """Render model disagreement radar chart."""
    with st.expander(f"🎯 模型分歧雷达 / Model Disagreement (index={md.disagreement_index:.2f})", expanded=False):
        if md.disagreement_index > md.threshold:
            st.error(f"⚠️ 分歧度 {md.disagreement_index:.2f} > 阈值 {md.threshold} — 强结论被禁止 / Strong conclusions blocked")
        else:
            st.success(f"✅ 分歧度 {md.disagreement_index:.2f} < 阈值 {md.threshold} — 模型基本一致 / Models roughly agree")

        if md.opinions:
            # Radar chart
            categories = [o.model_name for o in md.opinions]
            dir_map = {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0}
            values = [dir_map.get(o.direction, 0) * o.strength for o in md.opinions]
            strengths = [o.strength for o in md.opinions]

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=strengths,
                theta=categories,
                fill="toself",
                name="Signal Strength",
                line=dict(color="#6366f1"),
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=300, margin=dict(l=40, r=40, t=30, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Table
            for o in md.opinions:
                icon = "🟢" if o.direction == "bullish" else "🔴" if o.direction == "bearish" else "🟡"
                st.markdown(f"- {icon} **{o.model_name}**: {o.direction} (strength={o.strength:.2f}) — {o.rationale}")


# ==================== §7 Adversarial Panel ====================

def render_adversarial(adv: AdversarialResult):
    """Render adversarial check results."""
    color = "#ef4444" if adv.adversarial_strength > 0.6 else "#f59e0b" if adv.adversarial_strength > 0.3 else "#10b981"
    with st.expander(f"⚔️ 反对者检测 / Adversarial Check (strength={adv.adversarial_strength:.2f})", expanded=False):
        st.markdown(f"""<div style="text-align:center; padding:0.5rem">
            <span style="font-size:2em; color:{color}">{adv.adversarial_strength:.0%}</span><br>
            <small>反对强度 / Adversarial Strength</small>
        </div>""", unsafe_allow_html=True)

        if adv.conclusion_downgraded:
            st.warning(f"⬇️ 结论被降级: {adv.original_level} → {adv.downgraded_level} / Conclusion downgraded")

        if adv.counter_arguments:
            st.markdown("**反对论点 / Counter-Arguments:**")
            for ca in adv.counter_arguments:
                st.markdown(f"- 🗡️ {ca}")

        if adv.refuting_evidence:
            st.markdown("**反驳证据 / Refuting Evidence:**")
            for re_ in adv.refuting_evidence:
                st.markdown(f"- 📌 {re_}")


# ==================== §8 Refusal Panel ====================

def render_refusal(refusal: RefusalReport):
    """Render refusal report."""
    st.error(f"⛔ 系统拒答 / System Refused — 原因: {refusal.reason.value}")
    st.markdown(f"**说明**: {refusal.explanation}")
    if refusal.missing_conditions:
        st.markdown("**需要满足的条件:**")
        for i, cond in enumerate(refusal.missing_conditions, 1):
            st.markdown(f"{i}. {cond}")
    if refusal.can_reevaluate_when:
        st.info(f"🔄 可重新评估: {refusal.can_reevaluate_when}")


# ==================== §4 Blind Test Results ====================

def render_blind_test_results(suite: BlindTestSuite):
    """Render time-rewind blind test results."""
    if not suite.results:
        st.warning("无盲测结果 / No blind test results")
        return

    st.markdown("### 📊 盲测汇总 / Blind Test Summary")
    cols = st.columns(3)
    cols[0].metric("方向准确率", f"{suite.overall_direction_accuracy:.0%}")
    cols[1].metric("平均绝对误差", f"{suite.mean_absolute_error:.4f}")
    cols[2].metric("拐点检测率", f"{suite.turning_point_detection_rate:.0%}")

    # Results table
    rows = []
    for r in suite.results:
        icon = "✅" if r.direction_correct else "❌"
        rows.append({
            "截止日期": r.cutoff_date,
            "预测方向": r.predicted_direction,
            "实际方向": r.actual_direction,
            "正确": icon,
            "预测值": f"{r.predicted_value:.2f}",
            "实际值": f"{r.actual_value:.2f}",
            "误差": f"{r.absolute_error:.4f}",
            "拐点检测": f"{r.early_detection_score:.2f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Error distribution
    errors = [r.absolute_error for r in suite.results]
    if len(errors) > 2:
        fig = go.Figure(go.Histogram(x=errors, nbinsx=10, marker_color="#6366f1"))
        fig.update_layout(
            title="预测误差分布 / Error Distribution",
            xaxis_title="Absolute Error", yaxis_title="Count",
            height=250, margin=dict(l=40, r=20, t=40, b=30),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)


# ==================== §5 Fragility Map ====================

def render_fragility_map(fmap: FragilityMap):
    """Render system fragility heatmap."""
    if not fmap.nodes:
        st.warning("无脆弱性数据 / No fragility data")
        return

    st.markdown("### 🗺️ 系统脆弱性 / Fragility Map")
    cols = st.columns(2)
    cols[0].metric("反脆弱性评分", f"{fmap.system_antifragility_score:.2f}")
    cols[1].metric("最脆弱节点", fmap.most_fragile_node or "N/A")

    # Heatmap
    hd = fmap.heatmap_data
    if hd and "node_ids" in hd:
        data = []
        metrics = ["volatility_impact", "innovation_impact", "health_impact"]
        labels = ["波动率影响%", "创新力影响%", "健康度影响%"]
        for mi, label in zip(metrics, labels):
            if mi in hd:
                for nid, val in zip(hd["node_ids"], hd[mi]):
                    data.append({"节点": str(nid)[:10], "指标": label, "影响": val})

        if data:
            heat_df = pd.DataFrame(data)
            pivot = heat_df.pivot(index="指标", columns="节点", values="影响")
            fig = px.imshow(
                pivot.values,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                color_continuous_scale="RdYlGn_r",
                aspect="auto",
            )
            fig.update_layout(
                height=250, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

    # Top 5 most fragile
    top5 = sorted(fmap.nodes, key=lambda n: n.composite_fragility, reverse=True)[:5]
    for node in top5:
        st.markdown(
            f"- **{node.node_id}** (fragility={node.composite_fragility:.3f}): "
            f"波动率Δ={node.impact_on_volatility:+.1f}%, "
            f"创新Δ={node.impact_on_innovation:+.1f}%, "
            f"健康Δ={node.impact_on_health:+.1f}%"
        )


# ==================== §6 Metric Fatigue ====================

def render_metric_fatigue(report: MetricFatigueReport):
    """Render metric fatigue detection results."""
    n_alerts = len(report.alerts)
    severity_icon = "🔴" if n_alerts > 3 else "🟡" if n_alerts > 0 else "🟢"

    with st.expander(f"{severity_icon} 指标疲劳检测 / Metric Fatigue ({n_alerts} alerts)", expanded=(n_alerts > 0)):
        cols = st.columns(2)
        cols[0].metric("冗余度评分", f"{report.overall_redundancy_score:.2f}")
        cols[1].metric("Goodhart风险", f"{report.goodhart_risk_score:.2f}")

        if report.alerts:
            for alert in report.alerts:
                color = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(alert.severity, "⚪")
                pair_str = f"{alert.metric_pair[0]}—{alert.metric_pair[1]}" if isinstance(alert.metric_pair, (list, tuple)) else str(alert.metric_pair)
                st.markdown(f"{color} **[{alert.alert_type}]** {pair_str}: {alert.description}")
        else:
            st.success("✅ 所有指标运行正常，未检测到疲劳 / All metrics healthy")

        # Correlation matrix heatmap
        if report.correlation_matrix_current:
            corr = report.correlation_matrix_current
            keys = sorted(corr.keys())
            matrix = [[corr.get(r, {}).get(c, 0) for c in keys] for r in keys]
            fig = px.imshow(
                matrix, x=keys, y=keys,
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                aspect="auto",
            )
            fig.update_layout(
                title="当前指标相关性矩阵 / Current Correlation Matrix",
                height=300, margin=dict(l=10, r=10, t=40, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)


# ==================== §10-§16 System Health Dashboard ====================

def render_system_health(report: SystemHealthReport):
    """Render the full System Health / Meta-Monitoring dashboard."""
    total = report.total_issues
    icon = "🔴" if total > 5 else "🟡" if total > 0 else "🟢"

    st.markdown(f"""<div style="border: 1px solid #6366f1; border-radius: 12px;
        padding: 1rem; background: rgba(99,102,241,0.08); margin: 0.5rem 0">
        <h3>{icon} 系统自检仪表盘 / System Health Dashboard</h3>
        <p>检测到 <b>{total}</b> 个需要关注的问题 / <b>{total}</b> issues detected</p>
    </div>""", unsafe_allow_html=True)

    if report.bug_attribution:
        _render_bug_attribution(report.bug_attribution)
    if report.inertia:
        _render_inertia(report.inertia)
    if report.assumption_drift:
        _render_assumption_drift(report.assumption_drift)
    if report.silent_failure:
        _render_silent_failure(report.silent_failure)
    if report.meta_consistency:
        _render_meta_consistency(report.meta_consistency)
    if report.snapshot:
        _render_snapshot(report.snapshot)


def _render_bug_attribution(ba: BugAttributionReport):
    """§10 Bug Attribution Minimizer."""
    n = len(ba.attributions)
    must_fix = ba.must_fix_count
    icon = "🔴" if must_fix > 0 else "🟡" if n > 0 else "🟢"
    with st.expander(f"{icon} §10 错误归因 / Bug Attribution ({n} items, {must_fix} must-fix)", expanded=(must_fix > 0)):
        if not ba.attributions:
            st.success("✅ 未检测到异常 / No anomalies detected")
            return
        for a in ba.attributions:
            urgency_color = {"must_fix": "🔴", "tolerable": "🟡", "monitor": "🔵"}
            source_label = {"data_anomaly": "📊 数据", "model_instability": "⚙️ 模型",
                           "metric_conflict": "📏 指标", "assumption_failure": "⚠️ 假设"}
            st.markdown(
                f"{urgency_color.get(a.urgency.value, '⚪')} "
                f"**[{source_label.get(a.source.value, a.source.value)}]** "
                f"{a.description}"
            )
            st.markdown(f"  💡 *{a.suggested_fix}*")


def _render_inertia(ir: InertiaReport):
    """§11 Decision Inertia Monitor."""
    n = len(ir.alerts)
    icon = "🔴" if ir.overall_inertia_score > 0.6 else "🟡" if n > 0 else "🟢"
    with st.expander(f"{icon} §11 决策惯性 / Decision Inertia (score={ir.overall_inertia_score:.2f})", expanded=(n > 0)):
        if not ir.alerts:
            st.success("✅ 系统响应正常 / System responsiveness OK")
            return
        st.metric("惯性评分 / Inertia Score", f"{ir.overall_inertia_score:.2f}",
                  help="0=灵敏响应, 1=完全惰性 / 0=responsive, 1=fully inert")
        for a in ir.alerts:
            sev = {"high": "🔴", "medium": "🟡", "low": "🔵"}.get(a.severity, "⚪")
            cause_label = {"data_stale": "数据陈旧", "model_conservative": "模型保守",
                          "weight_structure": "权重结构"}.get(a.cause, a.cause)
            st.markdown(f"{sev} **[{cause_label}]** {a.description}")


def _render_assumption_drift(ad: AssumptionDriftReport):
    """§12 Assumption Drift Tracker."""
    n_implicit = ad.implicit_failure_count
    icon = "🔴" if n_implicit >= 2 else "🟡" if n_implicit > 0 else "🟢"
    with st.expander(f"{icon} §12 假设漂移 / Assumption Drift ({n_implicit} implicit failures)", expanded=(n_implicit > 0)):
        if not ad.drifts:
            st.success("✅ 所有假设仍然成立 / All assumptions still valid")
            return
        for d in ad.drifts:
            status = "🔴 隐性失效" if d.implicit_failure else "🟢 正常"
            drift_bar = int(min(1.0, d.drift_magnitude) * 100)
            st.markdown(f"""<div style="margin:6px 0">
                <b>{status}</b> {d.assumption_description}
                <div style="display:flex; align-items:center; gap:8px; margin-top:4px">
                    <span style="font-size:0.8em; width:80px">漂移幅度:</span>
                    <div style="flex:1; background:#333; border-radius:4px; height:6px">
                        <div style="width:{drift_bar}%; background:{'#ef4444' if d.implicit_failure else '#10b981'};
                            height:6px; border-radius:4px"></div>
                    </div>
                    <span style="font-size:0.8em">{d.drift_magnitude:.2f}</span>
                </div>
            </div>""", unsafe_allow_html=True)


def _render_silent_failure(sf: SilentFailureReport):
    """§13 Silent Failure Detector."""
    n = len(sf.alerts)
    icon = "🔴" if sf.degraded else "🟡" if n > 0 else "🟢"
    with st.expander(f"{icon} §13 静默失败 / Silent Failure ({n} alerts)", expanded=sf.degraded):
        if sf.degraded:
            st.error("⚠️ **当前分析可能已退化为形式化输出** / "
                     "**Current analysis may have degraded to formalistic output**")
        if not sf.alerts:
            st.success("✅ 输出信息增量正常 / Output information content normal")
            return
        for a in sf.alerts:
            sev = {"high": "🔴", "medium": "🟡", "low": "🔵"}.get(a.severity, "⚪")
            type_label = {
                "explanation_repetition": "解释重复",
                "neutral_drift": "中性漂移",
                "zero_information_gain": "零信息增量",
            }.get(a.failure_type, a.failure_type)
            st.markdown(f"{sev} **[{type_label}]** {a.description}")


def _render_meta_consistency(mc: MetaConsistencyReport):
    """§14 Meta-Consistency Check."""
    n = len(mc.violations)
    icon = "🔴" if mc.strong_conclusion_blocked else "🟡" if n > 0 else "🟢"
    with st.expander(f"{icon} §14 跨模块一致性 / Meta-Consistency ({n} violations)", expanded=(n > 0)):
        if mc.strong_conclusion_blocked:
            st.error("⛔ 检测到结构性矛盾，强结论已被禁止 / "
                     "Structural contradictions detected — strong conclusions blocked")
        if not mc.violations:
            st.success("✅ 跨模块输出一致 / Cross-module outputs consistent")
            return
        for v in mc.violations:
            sev = {"high": "🔴", "medium": "🟡", "low": "🔵"}.get(v.severity, "⚪")
            st.markdown(f"{sev} **[{v.module_a} ↔ {v.module_b}]** {v.description}")


def _render_snapshot(snap: ReasoningSnapshot):
    """§15 Versioned Reasoning Snapshot."""
    with st.expander("📸 §15 推理快照 / Reasoning Snapshot", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.metric("Snapshot ID", snap.snapshot_id[:12] + "...")
        c2.metric("Data Hash", snap.data_hash[:12] + "...")
        c3.metric("Data Rows", snap.data_rows)

        c4, c5, c6 = st.columns(3)
        c4.metric("结论等级", snap.conclusion_level)
        c5.metric("分歧度", f"{snap.disagreement_index:.2f}")
        c6.metric("反对强度", f"{snap.adversarial_strength:.2f}")

        st.json(snap.evidence_summary)
        st.caption(f"⏰ {snap.timestamp} | Version: {snap.system_version}")


def render_self_check(report: SelfCheckReport):
    """§16 Self-Check Report."""
    icon = "🟢" if report.merge_allowed else "🔴"
    with st.expander(f"{icon} §16 自检点 / Self-Check (merge={'允许' if report.merge_allowed else '拒绝'})", expanded=not report.merge_allowed):
        for item in report.items:
            answer_icon = "❌ 是" if item.answer else "✅ 否"
            st.markdown(f"**Q:** {item.question}")
            st.markdown(f"**A:** {answer_icon} — {item.explanation}")
        if not report.merge_allowed:
            st.error("⛔ 自检未通过，建议拒绝合并此功能 / Self-check failed — merge not recommended")
