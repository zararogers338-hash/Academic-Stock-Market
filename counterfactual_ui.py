# counterfactual_ui.py
# Streamlit UI components for the Counterfactual Impact Engine
# =============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from counterfactual_engine import (
    CounterfactualEngine,
    CounterfactualResult,
    DependencyCentralityResult,
    INDEX_COLS,
)
from counterfactual_interpreter import (
    interpret_counterfactual,
    enhance_with_llm,
    report_to_json as interp_report_to_json,
    report_to_markdown,
    InterpretationReport,
)
from i18n import t, get_i18n


# ── Translations (inline; extend i18n.py later if desired) ──────────────

_TR = {
    "zh": {
        "cf_tab": "🔬 反事实分析",
        "cf_title": "反事实影响引擎",
        "cf_desc": (
            "模拟移除一个或多个时间节点后，系统指标如何变化。"
            "所有结果均基于模型假设，不构成价值判断。"
        ),
        "cf_mode": "分析模式",
        "cf_single": "单节点移除",
        "cf_multi": "多节点移除",
        "cf_targeted": "目标选择移除",
        "cf_stress": "随机压力测试",
        "cf_centrality": "依赖中心性评分",
        "cf_select_node": "选择要移除的时间节点（行号）",
        "cf_select_multi": "选择要移除的多个节点",
        "cf_n_remove": "移除节点数",
        "cf_n_trials": "试验次数",
        "cf_criterion": "选择标准",
        "cf_run": "▶ 运行分析",
        "cf_run_centrality": "▶ 计算中心性",
        "cf_results": "分析结果",
        "cf_delta_table": "指标变化表",
        "cf_cascade": "启用级联模拟",
        "cf_cascade_steps": "级联步数",
        "cf_shock": "启用冲击吸收分析",
        "cf_cascade_title": "级联影响轨迹",
        "cf_shock_title": "冲击吸收曲线",
        "cf_centrality_title": "依赖中心性得分",
        "cf_export_json": "📥 导出 JSON",
        "cf_disclaimer": (
            "⚠️ 免责声明：所有分析结果均为模型内部模拟，"
            "基于计算假设，不构成对任何研究的价值判断，"
            "不应被用于倡导审查或抑制研究。"
        ),
        "cf_highest_p": "最高论文产出",
        "cf_lowest_p": "最低论文产出",
        "cf_highest_total": "最高综合指数",
        "cf_most_recent": "最近时间点",
        "cf_oldest": "最早时间点",
        "cf_sample_size": "采样节点数（空=全部）",
        "cf_stab_step": "稳定步数",
        "cf_half_life": "半衰期步数",
        "cf_stab_pct": "残余偏差 %",
        "cf_stress_summary": "压力测试汇总",
        "cf_baseline": "基线值",
        "cf_counterfactual": "反事实值",
        "cf_abs_delta": "绝对变化",
        "cf_rel_delta": "相对变化 %",
        "cf_interp_title": "🧠 AI 解读",
        "cf_interp_enable": "生成 AI 解读报告",
        "cf_interp_llm": "使用 LLM 增强解读（需连接 AI 后端）",
        "cf_interp_export": "📥 导出解读报告 (JSON)",
        "cf_interp_export_md": "📄 导出解读报告 (Markdown)",
    },
    "en": {
        "cf_tab": "🔬 Counterfactual",
        "cf_title": "Counterfactual Impact Engine",
        "cf_desc": (
            "Simulate removing one or more time-point nodes and observe "
            "how system-wide indices change.  All results are conditional "
            "on model assumptions and do not constitute value judgments."
        ),
        "cf_mode": "Analysis Mode",
        "cf_single": "Single-Node Removal",
        "cf_multi": "Multi-Node Removal",
        "cf_targeted": "Targeted Removal",
        "cf_stress": "Random Stress Test",
        "cf_centrality": "Dependency Centrality",
        "cf_select_node": "Select time-point node (row index)",
        "cf_select_multi": "Select multiple nodes to remove",
        "cf_n_remove": "Nodes to remove",
        "cf_n_trials": "Number of trials",
        "cf_criterion": "Selection criterion",
        "cf_run": "▶ Run Analysis",
        "cf_run_centrality": "▶ Compute Centrality",
        "cf_results": "Results",
        "cf_delta_table": "Index Delta Table",
        "cf_cascade": "Enable cascade simulation",
        "cf_cascade_steps": "Cascade steps",
        "cf_shock": "Enable shock absorption analysis",
        "cf_cascade_title": "Cascading Impact Trace",
        "cf_shock_title": "Shock Absorption Curve",
        "cf_centrality_title": "Dependency Centrality Scores",
        "cf_export_json": "📥 Export JSON",
        "cf_disclaimer": (
            "⚠️ Disclaimer: All analysis results are internal model "
            "simulations, conditional on computational assumptions.  "
            "They do not constitute value judgments and should not be "
            "used to advocate suppression of research."
        ),
        "cf_highest_p": "Highest paper count",
        "cf_lowest_p": "Lowest paper count",
        "cf_highest_total": "Highest composite index",
        "cf_most_recent": "Most recent",
        "cf_oldest": "Oldest",
        "cf_sample_size": "Sample size (empty = all)",
        "cf_stab_step": "Stabilisation step",
        "cf_half_life": "Half-life (steps)",
        "cf_stab_pct": "Residual deviation %",
        "cf_stress_summary": "Stress Test Summary",
        "cf_baseline": "Baseline",
        "cf_counterfactual": "Counterfactual",
        "cf_abs_delta": "Abs. Δ",
        "cf_rel_delta": "Rel. Δ %",
        "cf_interp_title": "🧠 AI Interpretation",
        "cf_interp_enable": "Generate AI Interpretation Report",
        "cf_interp_llm": "Enhance with LLM (requires AI backend connection)",
        "cf_interp_export": "📥 Export Interpretation (JSON)",
        "cf_interp_export_md": "📄 Export Interpretation (Markdown)",
    },
}


def _t(key: str) -> str:
    """Local translation helper."""
    lang = get_i18n().lang if get_i18n() else "en"
    return _TR.get(lang, _TR["en"]).get(key, key)


# ── Main render function (called from main.py) ─────────────────────────

def _init_cf_state():
    """Ensure all counterfactual session state keys exist."""
    defaults = {
        "cf_result": None,
        "cf_results_batch": None,
        "cf_centrality_result": None,
        "cf_engine": None,
        "cf_interp_report": None,
        "cf_llm_report": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_counterfactual_tab(datasets: dict, ai_opts: dict = None):
    """Render the full Counterfactual tab inside the Streamlit layout."""
    _init_cf_state()

    st.subheader(_t("cf_title"))
    st.markdown(_t("cf_desc"))
    st.info(_t("cf_disclaimer"))

    if not datasets:
        st.warning(t("err_no_data") if hasattr(t, "__call__") else "No data loaded.")
        return

    ds_name = st.selectbox(
        t("select_dataset") if callable(t) else "Dataset",
        list(datasets.keys()),
        key="cf_ds",
    )
    df = datasets[ds_name]

    # Initialise engine
    try:
        engine = CounterfactualEngine(df)
        st.session_state.cf_engine = engine
    except Exception as e:
        st.error(f"Engine initialisation failed: {e}")
        return

    st.markdown(f"**Nodes available:** {engine.n_nodes}")

    # ── Mode selector ───────────────────────────────────────────────
    modes = {
        "single": _t("cf_single"),
        "multi": _t("cf_multi"),
        "targeted": _t("cf_targeted"),
        "stress": _t("cf_stress"),
        "centrality": _t("cf_centrality"),
    }
    mode = st.radio(_t("cf_mode"), list(modes.keys()),
                     format_func=lambda x: modes[x], horizontal=True)

    # ── Shared options ──────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        run_cascade = st.checkbox(_t("cf_cascade"), value=False, key="cf_casc")
        cascade_steps = st.slider(_t("cf_cascade_steps"), 2, 20, 5, key="cf_csteps") if run_cascade else 5
    with c2:
        run_shock = st.checkbox(_t("cf_shock"), value=False, key="cf_shock_cb")

    # ── Mode-specific UI & run buttons ──────────────────────────────
    if mode == "single":
        node_options = {i: f"{i} — {str(df.iloc[i]['date'])[:10] if 'date' in df.columns else i}" for i in range(engine.n_nodes)}
        selected = st.selectbox(
            _t("cf_select_node"),
            list(node_options.keys()),
            format_func=lambda x: node_options[x],
            key="cf_single_sel",
        )
        if st.button(_t("cf_run"), key="cf_run_single", type="primary"):
            with st.spinner("Computing…"):
                result = engine.remove_nodes(
                    selected,
                    run_cascade=run_cascade,
                    cascade_steps=cascade_steps,
                    run_shock_absorption=run_shock,
                )
                st.session_state.cf_result = result
                st.session_state.cf_results_batch = None
                st.session_state.cf_centrality_result = None
                # Auto-generate rule-based interpretation
                lang = get_i18n().lang if get_i18n() else "en"
                st.session_state.cf_interp_report = interpret_counterfactual(result, centrality=None, lang=lang)
                st.session_state.cf_llm_report = None

    elif mode == "multi":
        node_options = [
            f"{i} — {str(df.iloc[i]['date'])[:10] if 'date' in df.columns else i}"
            for i in range(engine.n_nodes)
        ]
        selected_labels = st.multiselect(
            _t("cf_select_multi"), node_options, key="cf_multi_sel",
        )
        selected_indices = [int(s.split(" —")[0]) for s in selected_labels]
        if st.button(_t("cf_run"), key="cf_run_multi", type="primary") and selected_indices:
            with st.spinner("Computing…"):
                result = engine.remove_nodes(
                    selected_indices,
                    run_cascade=run_cascade,
                    cascade_steps=cascade_steps,
                    run_shock_absorption=run_shock,
                )
                st.session_state.cf_result = result
                st.session_state.cf_results_batch = None
                st.session_state.cf_centrality_result = None
                lang = get_i18n().lang if get_i18n() else "en"
                st.session_state.cf_interp_report = interpret_counterfactual(result, centrality=None, lang=lang)
                st.session_state.cf_llm_report = None

    elif mode == "targeted":
        criteria_map = {
            "highest_p": _t("cf_highest_p"),
            "lowest_p": _t("cf_lowest_p"),
            "highest_total": _t("cf_highest_total"),
            "most_recent": _t("cf_most_recent"),
            "oldest": _t("cf_oldest"),
        }
        criterion = st.selectbox(
            _t("cf_criterion"),
            list(criteria_map.keys()),
            format_func=lambda x: criteria_map[x],
            key="cf_crit",
        )
        n_remove = st.slider(_t("cf_n_remove"), 1, max(1, engine.n_nodes // 2), 3, key="cf_nrem")
        if st.button(_t("cf_run"), key="cf_run_tgt", type="primary"):
            with st.spinner("Computing…"):
                result = engine.targeted_removal(
                    criterion=criterion,
                    n_remove=n_remove,
                    run_cascade=run_cascade,
                    cascade_steps=cascade_steps,
                    run_shock_absorption=run_shock,
                )
                st.session_state.cf_result = result
                st.session_state.cf_results_batch = None
                st.session_state.cf_centrality_result = None
                lang = get_i18n().lang if get_i18n() else "en"
                st.session_state.cf_interp_report = interpret_counterfactual(result, centrality=None, lang=lang)
                st.session_state.cf_llm_report = None

    elif mode == "stress":
        c1, c2 = st.columns(2)
        n_remove = c1.slider(_t("cf_n_remove"), 1, max(1, engine.n_nodes // 2), 3, key="cf_stress_nr")
        n_trials = c2.slider(_t("cf_n_trials"), 1, 50, 10, key="cf_stress_nt")
        if st.button(_t("cf_run"), key="cf_run_stress", type="primary"):
            with st.spinner("Computing…"):
                st.session_state.cf_results_batch = engine.random_stress_test(n_remove=n_remove, n_trials=n_trials)
                st.session_state.cf_result = None
                st.session_state.cf_centrality_result = None
                st.session_state.cf_interp_report = None
                st.session_state.cf_llm_report = None

    elif mode == "centrality":
        sample_input = st.number_input(
            _t("cf_sample_size"),
            min_value=0,
            max_value=engine.n_nodes,
            value=min(engine.n_nodes, 50),
            key="cf_sample",
        )
        sample_size = sample_input if sample_input > 0 else None
        if st.button(_t("cf_run_centrality"), key="cf_run_cent", type="primary"):
            with st.spinner("Computing…"):
                st.session_state.cf_centrality_result = engine.dependency_centrality(sample_size=sample_size)
                st.session_state.cf_result = None
                st.session_state.cf_results_batch = None
                st.session_state.cf_interp_report = None
                st.session_state.cf_llm_report = None

    # ── Display results (read from session_state) ───────────────────
    if st.session_state.cf_result is not None:
        _display_single_result(
            st.session_state.cf_result,
            engine,
            ai_opts=ai_opts,
        )

    if st.session_state.cf_results_batch is not None:
        _display_stress_results(st.session_state.cf_results_batch)

    if st.session_state.cf_centrality_result is not None:
        _display_centrality(st.session_state.cf_centrality_result, engine)


# ── Result display helpers ──────────────────────────────────────────────

def _display_single_result(
    result: CounterfactualResult,
    engine: CounterfactualEngine,
    ai_opts: dict = None,
):
    st.markdown("---")
    st.subheader(_t("cf_results"))

    st.markdown(
        f"**Removed nodes:** {result.removed_indices}  \n"
        f"**Removed dates:** {', '.join(result.removed_dates)}"
    )

    # Delta table
    st.markdown(f"#### {_t('cf_delta_table')}")
    rows = []
    for col, nd in result.deltas.items():
        rows.append({
            "Index": nd.index_name,
            _t("cf_baseline"): round(nd.baseline_value, 4),
            _t("cf_counterfactual"): round(nd.counterfactual_value, 4),
            _t("cf_abs_delta"): round(nd.absolute_delta, 4),
            _t("cf_rel_delta"): round(nd.relative_delta_pct, 4),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Bar chart of deltas
    fig = go.Figure()
    cols_list = list(result.deltas.keys())
    abs_deltas = [result.deltas[c].absolute_delta for c in cols_list]
    colors = ["#00ff88" if d >= 0 else "#ff4466" for d in abs_deltas]
    fig.add_trace(go.Bar(x=cols_list, y=abs_deltas, marker_color=colors, name="Δ"))
    fig.update_layout(
        title="Absolute Index Deltas After Removal",
        template="plotly_dark", height=350,
        yaxis_title="Δ value",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Cascade trace [EXT-B]
    if result.cascade_trace:
        st.markdown(f"#### {_t('cf_cascade_title')}")
        fig2 = go.Figure()
        steps_x = list(range(len(result.cascade_trace)))
        for col in INDEX_COLS:
            y_vals = [step.get(col, 0) for step in result.cascade_trace]
            fig2.add_trace(go.Scatter(
                x=steps_x, y=y_vals, mode="lines+markers", name=col,
            ))
            bl_val = result.baseline_summary.get(col, 0)
            fig2.add_trace(go.Scatter(
                x=[steps_x[0], steps_x[-1]], y=[bl_val, bl_val],
                mode="lines", line=dict(dash="dot", width=1),
                name=f"{col} baseline", showlegend=False,
            ))
        fig2.update_layout(
            template="plotly_dark", height=400,
            xaxis_title="Cascade Step", yaxis_title="Index Value",
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Shock absorption [EXT-C]
    if result.shock_absorption:
        sa = result.shock_absorption
        st.markdown(f"#### {_t('cf_shock_title')}")
        mc = st.columns(3)
        mc[0].metric(_t("cf_stab_step"), sa.stabilization_step)
        mc[1].metric(_t("cf_half_life"), sa.half_life_steps if sa.half_life_steps is not None else "N/A")
        mc[2].metric(_t("cf_stab_pct"), f"{sa.stabilization_pct:.2f}%")

        if sa.recovery_curve:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=list(range(len(sa.recovery_curve))),
                y=sa.recovery_curve,
                mode="lines+markers",
                fill="tozeroy",
                fillcolor="rgba(255,170,0,0.15)",
                line=dict(color="#ffaa00"),
                name="Residual Deviation",
            ))
            fig3.update_layout(
                template="plotly_dark", height=300,
                xaxis_title="Step", yaxis_title="RMS Deviation",
            )
            st.plotly_chart(fig3, use_container_width=True)

    # ═══════════════════════════════════════════════════════════════
    # AI Interpretation Layer (always displayed by default)
    # ═══════════════════════════════════════════════════════════════
    st.markdown("---")
    st.subheader(_t("cf_interp_title"))

    # Tier 1 report is always available (generated at run time, stored in session)
    report = st.session_state.get("cf_interp_report")
    if report is None:
        # Fallback: regenerate if somehow missing
        lang = get_i18n().lang if get_i18n() else "en"
        report = interpret_counterfactual(result, centrality=None, lang=lang)
        st.session_state.cf_interp_report = report

    # Always render the rule-based interpretation
    _render_interpretation_report(report)

    # ── LLM Enhancement: button-triggered ────────────────────────
    st.markdown("---")
    llm_col1, llm_col2 = st.columns([3, 1])
    with llm_col1:
        st.markdown(f"**🤖 {_t('cf_interp_llm')}**")
    with llm_col2:
        run_llm = st.button("🚀 AI", key="cf_run_llm_btn", type="primary")

    if run_llm:
        if ai_opts:
            try:
                from ai_engine import call_ai
                lang = get_i18n().lang if get_i18n() else "en"
                with st.spinner("LLM enhancing…"):
                    enhanced = enhance_with_llm(
                        report, call_ai, ai_kwargs=ai_opts, lang=lang,
                    )
                    st.session_state.cf_llm_report = enhanced
                    st.session_state.cf_interp_report = enhanced
            except Exception as exc:
                st.error(f"LLM enhancement failed: {exc}")
        else:
            st.warning("请先在侧边栏配置 AI 后端 / Please configure an AI backend in the sidebar first.")

    # Show LLM summary if available
    llm_report = st.session_state.get("cf_llm_report")
    if llm_report and llm_report.llm_enhanced_summary:
        st.markdown("#### 5. AI-Enhanced Summary")
        st.markdown(llm_report.llm_enhanced_summary)

    # ── Export buttons ───────────────────────────────────────────
    st.markdown("---")
    ec1, ec2, ec3 = st.columns(3)
    current_report = st.session_state.get("cf_interp_report", report)
    with ec1:
        st.download_button(
            _t("cf_interp_export"),
            interp_report_to_json(current_report),
            file_name="interpretation_report.json",
            mime="application/json",
            key="cf_dl_interp_json",
        )
    with ec2:
        st.download_button(
            _t("cf_interp_export_md"),
            report_to_markdown(current_report),
            file_name="interpretation_report.md",
            mime="text/markdown",
            key="cf_dl_interp_md",
        )
    with ec3:
        json_str = engine.result_to_json(result)
        st.download_button(
            _t("cf_export_json"),
            json_str,
            file_name="counterfactual_result.json",
            mime="application/json",
            key="cf_dl_single",
        )


def _render_interpretation_report(report: InterpretationReport):
    """Render an InterpretationReport within Streamlit."""

    # Model caveat
    st.info(f"📋 {report.model_caveat}")

    # Section 1: Structural Impact
    si = report.structural_impact
    scope_emoji = {"localized": "📍", "moderate": "📐", "systemic": "🌐"}.get(si.impact_scope, "❓")
    mag_emoji = {
        "negligible": "⚪", "minor": "🟢", "moderate": "🟡",
        "major": "🟠", "severe": "🔴",
    }.get(si.impact_magnitude, "❓")

    st.markdown("#### 1. Structural Impact Summary")
    st.markdown(si.narrative)
    mc = st.columns(2)
    mc[0].metric("Scope", f"{scope_emoji} {si.impact_scope}")
    mc[1].metric("Magnitude", f"{mag_emoji} {si.impact_magnitude}")

    # Section 2: Dependency Classification
    dc = report.dependency_classification
    cat_emoji = {
        "structurally_critical": "🔴",
        "conditionally_important": "🟡",
        "largely_substitutable": "🟢",
    }.get(dc.category, "⚪")

    st.markdown("#### 2. Dependency Classification")
    st.markdown(f"**{cat_emoji} {dc.category.replace('_', ' ').title()}** "
                f"(confidence: {dc.confidence})")
    st.markdown(dc.rationale)
    if dc.supporting_evidence:
        with st.expander("Supporting evidence"):
            for ev in dc.supporting_evidence:
                st.markdown(f"- {ev}")

    # Section 3: Mechanism Hypotheses
    st.markdown("#### 3. Mechanism Hypotheses")
    st.caption("*All hypotheses are interpretive, not causal proof.*")
    for h in report.mechanism_hypotheses:
        plaus_emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(h.plausibility, "⚪")
        with st.expander(f"{plaus_emoji} {h.hypothesis_id} — plausibility: {h.plausibility}"):
            st.markdown(h.statement)
            if h.supporting_signals:
                st.markdown("**Signals:** " + " · ".join(h.supporting_signals))
            st.caption(f"*{h.caveat}*")

    # Section 4: Sensitivity Notes
    st.markdown("#### 4. Sensitivity Notes")
    for s in report.sensitivity_notes:
        s_emoji = {"robust": "🟢", "moderately_sensitive": "🟡", "highly_sensitive": "🔴"}.get(s.assessment, "⚪")
        with st.expander(f"{s_emoji} {s.aspect} — {s.assessment.replace('_', ' ')}"):
            st.markdown(s.explanation)


def _display_stress_results(results: list):
    st.markdown("---")
    st.subheader(_t("cf_stress_summary"))

    # Aggregate deltas across trials
    records = []
    for i, r in enumerate(results):
        row = {"trial": i + 1, "removed": str(r.removed_indices)}
        for col, nd in r.deltas.items():
            row[f"{col}_Δ"] = nd.absolute_delta
            row[f"{col}_Δ%"] = nd.relative_delta_pct
        records.append(row)
    agg_df = pd.DataFrame(records)
    st.dataframe(agg_df, use_container_width=True, height=300)

    # Distribution of total delta
    if "total_Δ" in agg_df.columns:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=agg_df["total_Δ"], nbinsx=20,
            marker_color="#00aaff", opacity=0.8,
        ))
        fig.update_layout(
            title="Distribution of Composite Index Δ Across Trials",
            template="plotly_dark", height=350,
            xaxis_title="Δ total", yaxis_title="Count",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Export batch [EXT-E]
    json_str = CounterfactualEngine.batch_to_json(results)
    st.download_button(
        _t("cf_export_json"),
        json_str,
        file_name="stress_test_results.json",
        mime="application/json",
        key="cf_dl_batch",
    )


def _display_centrality(result: DependencyCentralityResult, engine: CounterfactualEngine):
    st.markdown("---")
    st.subheader(_t("cf_centrality_title"))

    mc = st.columns(2)
    mc[0].metric("Mean Score", f"{result.mean_score:.6f}")
    mc[1].metric("Std Score", f"{result.std_score:.6f}")

    # Score table
    bl = engine.baseline
    rows = []
    for idx in result.ranked_indices[:50]:  # show top 50
        date_str = str(bl.iloc[idx]["date"])[:10] if idx < len(bl) and "date" in bl.columns else "N/A"
        rows.append({
            "Node": idx,
            "Date": date_str,
            "Dependency Score": round(result.scores[idx], 8),
        })
    scores_df = pd.DataFrame(rows)
    st.dataframe(scores_df, use_container_width=True, height=350)

    # Bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[str(r["Node"]) for r in rows[:30]],
        y=[r["Dependency Score"] for r in rows[:30]],
        marker_color="#ff8800",
    ))
    fig.update_layout(
        title="Top Dependency Centrality Scores (higher = more structurally central)",
        template="plotly_dark", height=400,
        xaxis_title="Node Index", yaxis_title="Score",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Export [EXT-E]
    json_str = engine.centrality_to_json(result)
    st.download_button(
        _t("cf_export_json"),
        json_str,
        file_name="centrality_scores.json",
        mime="application/json",
        key="cf_dl_cent",
    )
