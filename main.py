# main.py
# Academic Stock Market System v5 - AI Native Edition / 学术股市系统v5 全盘AI原生版
# Every tab is powered by native AI analysis

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import traceback

from i18n import get_i18n, set_language, t
from data_parser import parse_uploaded, STD_COLS
from indices_calculator import compute_base_indices, add_technical_indicators, apply_custom_weights
from plotting import plot_dashboard
from predictor import AcademicStockPredictor, generate_prediction_summary
from ai_engine import call_ai, OllamaClient, RECOMMENDED_OLLAMA_MODELS, get_ollama_install_instructions
from advanced_charts_v5 import (
    plot_enhanced_candlestick, plot_distribution_histogram, plot_box_violin,
    plot_composition_pie, plot_nightingale_rose, plot_treemap,
    plot_correlation_heatmap, plot_scatter_matrix, plot_radar_chart,
    plot_parallel_coordinates, plot_waterfall, plot_seasonality,
    plot_drawdown, plot_volatility_cone, plot_cumulative_returns,
    plot_rolling_sharpe, plot_data_health_dashboard
)
from advanced_predictor import AdvancedPredictor
from counterfactual_ui import render_counterfactual_tab
from ai_native import (
    _compute_signals, compute_ai_kline_signals, compute_health_scores,
    build_kline_ai_prompt, build_prediction_ai_prompt, build_stats_ai_prompt,
    build_health_ai_prompt, build_compare_ai_prompt, build_data_ai_prompt,
    build_buysell_ai_prompt, _basic_stats
)
# ==================== Epistemic Integrity Layer ====================
from epistemic_types import AnalysisResult, ConclusionLevel
from unified_output import produce_analysis_result, export_analysis_result
from time_rewind import run_blind_test_suite
from system_fragility import compute_fragility_map
from metric_fatigue import detect_metric_fatigue
from system_health import run_full_system_health, run_self_check, describe_disabled_impact
from epistemic_ui import (
    render_analysis_result, render_blind_test_results,
    render_fragility_map, render_metric_fatigue,
    render_system_health, render_self_check,
)

st.set_page_config(page_title="Academic Stock Market v5 AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.main-header{font-size:2.5rem;font-weight:bold;background:linear-gradient(90deg,#00ffaa,#00aaff);
-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-align:center;padding:1rem 0}
.signal-buy{color:#00ff00;font-weight:bold;font-size:1.3em}.signal-sell{color:#ff4444;font-weight:bold;font-size:1.3em}.signal-hold{color:#ffff00;font-weight:bold;font-size:1.3em}
.health-good{color:#00ff00}.health-warn{color:#ffdd00}.health-bad{color:#ff0000}
.ai-badge{display:inline-block;background:linear-gradient(135deg,#6366f1,#8b5cf6);color:white;padding:2px 10px;
border-radius:12px;font-size:0.75em;font-weight:bold;margin-left:8px;vertical-align:middle}
.ai-panel{background:linear-gradient(135deg,#1a1a2e,#16213e);border:1px solid #6366f1;border-radius:12px;padding:1.5rem;margin:1rem 0}
.signal-card{border-radius:10px;padding:1rem;margin:0.5rem 0;text-align:center}
.signal-card-buy{background:linear-gradient(135deg,#064e3b,#065f46);border:1px solid #10b981}
.signal-card-sell{background:linear-gradient(135deg,#7f1d1d,#991b1b);border:1px solid #ef4444}
.signal-card-hold{background:linear-gradient(135deg,#78350f,#92400e);border:1px solid #f59e0b}
</style>""", unsafe_allow_html=True)


def safe_exec(func, *args, error_msg="Error", **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as e:
        st.error(f"{error_msg}: {e}")
        if st.session_state.get("debug_mode"):
            st.code(traceback.format_exc())
        return None


def init_session_state():
    defaults = {"datasets": {}, "parse_results": [], "current_field": None,
                "predictions": {}, "trend_analysis": {}, "adv_predictions": {},
                "ai_response": "", "show_predictions": False, "lang": "zh", "debug_mode": False,
                "ai_kline_result": "", "ai_pred_result": "", "ai_stats_result": "",
                "ai_health_result": "", "ai_compare_result": "", "ai_data_result": "",
                "ai_buysell_result": "", "ai_advchart_result": "",
                "last_analysis_result": None, "metric_fatigue_report": None,
                "blind_test_suite": None, "fragility_map": None,
                "system_health_report": None, "analysis_history": [],
                "system_health_enabled": {
                    "bug_attribution": True, "inertia": True,
                    "assumption_drift": True, "silent_failure": True,
                    "meta_consistency": True, "snapshot": True,
                }}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    set_language(st.session_state.lang)


def render_language_switcher():
    lang = st.sidebar.radio(t("lang_switch"), ["中文", "English"],
                            index=0 if st.session_state.lang == "zh" else 1, horizontal=True)
    new_lang = "zh" if lang == "中文" else "en"
    if new_lang != st.session_state.lang:
        st.session_state.lang = new_lang
        set_language(new_lang)
        st.rerun()


def render_sidebar():
    render_language_switcher()
    st.sidebar.markdown(f"## {t('sidebar_upload')}")
    uploaded_files = st.sidebar.file_uploader(t("sidebar_upload_label"),
        type=["csv","xlsx","xls","json","jsonl","txt","bib","pdf","docx","zip"], accept_multiple_files=True)
    field_name = st.sidebar.text_input(t("sidebar_field_name"), value="My Research Field")
    st.sidebar.markdown(f"### {t('sidebar_parse_opts')}")
    c1, c2 = st.sidebar.columns(2)
    prefer_month = c1.checkbox(t("monthly_agg"), value=False)
    infer_missing = c2.checkbox(t("infer_missing"), value=True)
    auto_fix = st.sidebar.checkbox(t("auto_fix_ratio"), value=True)
    seed = st.sidebar.number_input(t("random_seed"), value=42, min_value=0)

    if st.sidebar.button(t("btn_parse"), type="primary", use_container_width=True):
        if uploaded_files:
            with st.spinner(t("parsing")):
                results, combined_df, name = parse_uploaded(uploaded_files, field_name, prefer_month, infer_missing, auto_fix, seed)
                st.session_state.parse_results = results
                if combined_df is not None:
                    processed_df = compute_base_indices(combined_df)
                    st.session_state.datasets[name] = processed_df
                    st.session_state.current_field = name
                    # ===== Auto Metric Fatigue Detection =====
                    try:
                        st.session_state.metric_fatigue_report = detect_metric_fatigue(processed_df)
                    except Exception:
                        pass
                    st.sidebar.success(t("parse_success", len(results)))
                else:
                    st.sidebar.error(t("parse_fail"))
        else:
            st.sidebar.warning(t("upload_first"))

    if st.session_state.datasets:
        st.sidebar.markdown(f"### {t('loaded_datasets')}")
        for name, df in st.session_state.datasets.items():
            st.sidebar.markdown(f"- **{name}**: {len(df)} {t('records')}")
        if st.sidebar.button(t("btn_clear")):
            st.session_state.datasets = {}
            st.session_state.predictions = {}
            st.session_state.adv_predictions = {}
            st.rerun()

    st.sidebar.markdown("---")
    st.session_state.debug_mode = st.sidebar.checkbox("🐛 Debug", value=st.session_state.get("debug_mode", False))


def render_vis_options():
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"## {t('vis_options')}")
    show_sub = st.sidebar.checkbox(t("show_subindices"), value=True)
    tm_map = {"auto": t("time_auto"), "calendar": t("time_calendar"), "paper": t("time_paper")}
    time_mode = st.sidebar.radio(t("time_mode"), list(tm_map.keys()), format_func=lambda x: tm_map[x])
    smooth = st.sidebar.slider(t("smooth_window"), 1, 10, 1)
    tech = st.sidebar.multiselect(t("tech_indicators"), ["SMA20","EMA12","MACD","RSI","BB"], default=[])
    st.sidebar.markdown(f"### {t('index_weights')}")
    use_cw = st.sidebar.checkbox(t("custom_weights"), value=False)
    w_nq = st.sidebar.slider("NQ", 0.0, 1.0, 0.40, 0.05) if use_cw else 0.40
    w_dj = st.sidebar.slider("DJ", 0.0, 1.0, 0.35, 0.05) if use_cw else 0.35
    w_cph = st.sidebar.slider("CPH", 0.0, 1.0, 0.25, 0.05) if use_cw else 0.25
    return {"show_subindices": show_sub, "time_mode": time_mode, "smooth_window": smooth,
            "tech_indicators": tech, "use_custom": use_cw, "weights": (w_nq, w_dj, w_cph)}


def render_pred_options():
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"## {t('pred_settings')}")
    periods = st.sidebar.slider(t("pred_periods"), 1, 20, 5)
    mm = {"weighted_ensemble": t("method_ensemble"), "exponential_smoothing": t("method_exp_smooth"),
          "linear_trend": t("method_linear"), "momentum_based": t("method_momentum"), "arima_like": t("method_arima")}
    method = st.sidebar.selectbox(t("pred_method"), list(mm.keys()), format_func=lambda x: mm[x])
    conf = st.sidebar.select_slider(t("confidence_level"), [0.80,0.90,0.95,0.99], value=0.95, format_func=lambda x: f"{int(x*100)}%")
    targets = st.sidebar.multiselect(t("pred_targets"), ["total","NQ","DJ","CPH","AVI","AMI"], default=["total","NQ","DJ","CPH"])
    return {"periods": periods, "method": method, "confidence": conf, "targets": targets}


def render_ai_options():
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 🧠 AI Engine")
    ai_mode = st.sidebar.radio(t("ai_mode"), ["ollama","api","local"],
        format_func=lambda x: {"ollama":"🦙 Ollama","api":"☁️ API","local":"💻 GGUF"}[x], horizontal=True)
    temp = st.sidebar.slider(t("temperature"), 0.0, 2.0, 0.7, 0.1)
    if ai_mode == "ollama":
        url = st.sidebar.text_input(t("ollama_url"), value="http://localhost:11434")
        client = OllamaClient(url)
        if client.is_available():
            st.sidebar.success(f"✅ Ollama v{client.get_version()}")
            models = client.list_models()
            sel = st.sidebar.selectbox("Model", [m.name for m in models], key="omodel") if models else None
            with st.sidebar.expander(t("pull_model")):
                cat = st.selectbox("Cat", list(RECOMMENDED_OLLAMA_MODELS.keys()), key="ocat")
                recs = RECOMMENDED_OLLAMA_MODELS[cat]
                to_pull = st.selectbox("Model", [m[0] for m in recs],
                    format_func=lambda x: next((m[1] for m in recs if m[0]==x), x), key="opull")
                custom = st.text_input("Custom", key="ocustom")
                if st.button("📥 Pull", key="pbtn"):
                    prog = st.progress(0)
                    with st.spinner(f"Pulling {custom or to_pull}..."):
                        ok, msg = client.pull_model(custom or to_pull, lambda s,p: prog.progress(min(p/100,1)) if p>=0 else None)
                    (st.success if ok else st.error)(msg)
                    if ok: st.rerun()
            return {"mode":"ollama","ollama_url":url,"ollama_model":sel,"temperature":temp}
        else:
            st.sidebar.error("❌ Ollama not connected")
            with st.sidebar.expander(t("install_instructions")):
                st.markdown(get_ollama_install_instructions())
            return {"mode":"ollama","ollama_url":url,"ollama_model":None,"temperature":temp}
    elif ai_mode == "api":
        return {"mode":"api","api_key":st.sidebar.text_input("API Key",type="password"),
                "api_base":st.sidebar.text_input("API Base",value="https://api.openai.com/v1"),
                "model_name":st.sidebar.text_input("Model",value="gpt-3.5-turbo"),"temperature":temp}
    else:
        return {"mode":"local","gguf_file":st.sidebar.file_uploader("GGUF",type=["gguf"]),
                "gguf_path":st.sidebar.text_input("Path"),"n_ctx":st.sidebar.number_input("Context",value=2048),
                "n_gpu_layers":st.sidebar.number_input("GPU",value=0),"temperature":temp}


def _ai_available(ai_opts):
    if ai_opts["mode"] == "api" and ai_opts.get("api_key"):
        return True
    if ai_opts["mode"] == "ollama" and ai_opts.get("ollama_model"):
        return True
    if ai_opts["mode"] == "local" and (ai_opts.get("gguf_file") or ai_opts.get("gguf_path")):
        return True
    return False


def _run_ai(prompt, ai_opts, result_key):
    with st.spinner("🧠 AI 深度分析中... / AI Analyzing..."):
        response = call_ai(prompt, **ai_opts)
        st.session_state[result_key] = response
    return response


def _render_ai_badge():
    return '<span class="ai-badge">🧠 AI</span>'


def _render_ai_result(result_key):
    if st.session_state.get(result_key):
        st.markdown('<div class="ai-panel">', unsafe_allow_html=True)
        st.markdown(f"### 🧠 AI 智能分析报告 {_render_ai_badge()}", unsafe_allow_html=True)
        st.markdown(st.session_state[result_key])
        st.markdown('</div>', unsafe_allow_html=True)


def _render_signal_cards(signals):
    overall = signals.get("overall", "HOLD")
    confidence = signals.get("confidence", 0.5)
    if "BUY" in overall:
        emoji, color_class = "📈", "signal-card-buy"
        zh_text = "强烈买入" if "STRONG" in overall else "建议买入"
    elif "SELL" in overall:
        emoji, color_class = "📉", "signal-card-sell"
        zh_text = "强烈卖出" if "STRONG" in overall else "建议卖出"
    else:
        emoji, color_class = "⏸️", "signal-card-hold"
        zh_text = "持有观望"
    st.markdown(f"""<div class="{color_class} signal-card">
        <h2>{emoji} {zh_text}</h2>
        <p>综合信号: <b>{overall}</b> | 置信度: <b>{confidence:.0%}</b></p>
    </div>""", unsafe_allow_html=True)
    sig_items = signals.get("signals", {})
    if sig_items:
        cols = st.columns(min(len(sig_items), 6))
        for i, (name, info) in enumerate(sig_items.items()):
            with cols[i % len(cols)]:
                sig = info["signal"]
                if sig == "BUY":
                    st.markdown(f'<span class="signal-buy">🟢 {name}: 买入</span><br><small>{info["desc"]}</small>', unsafe_allow_html=True)
                elif sig == "SELL":
                    st.markdown(f'<span class="signal-sell">🔴 {name}: 卖出</span><br><small>{info["desc"]}</small>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="signal-hold">🟡 {name}: 观望</span><br><small>{info["desc"]}</small>', unsafe_allow_html=True)


# ==================== MAIN DASHBOARD ====================
def render_main(datasets, vis_opts, pred_opts, ai_opts):
    st.markdown(f'<h1 class="main-header">🧠 {t("app_title")} - AI Native</h1>', unsafe_allow_html=True)
    if not datasets:
        render_welcome()
        return
    tab_names = ["📈 K线+AI", "📊 高级+AI", "🔮 预测+AI", "📋 数据+AI",
                 "🤖 AI中心", "📊 统计+AI", "🏥 健康+AI", "🔄 对比+AI",
                 "💰 买卖AI", "📥 导出", "🔬 Counterfactual", "🛡️ Epistemic"]
    tabs = st.tabs(tab_names)
    processed = {}
    for name, df in datasets.items():
        dc = df.copy()
        if vis_opts["use_custom"]:
            dc = apply_custom_weights(dc, *vis_opts["weights"])
        if vis_opts["tech_indicators"]:
            dc = add_technical_indicators(dc, vis_opts["tech_indicators"])
        processed[name] = dc
    with tabs[0]: safe_exec(render_kline_tab, processed, vis_opts, ai_opts, error_msg="K-line error")
    with tabs[1]: safe_exec(render_adv_charts_tab, processed, ai_opts, error_msg="Charts error")
    with tabs[2]: safe_exec(render_pred_tab, processed, pred_opts, ai_opts, error_msg="Prediction error")
    with tabs[3]: safe_exec(render_data_tab, processed, ai_opts, error_msg="Data error")
    with tabs[4]: safe_exec(render_ai_tab, processed, ai_opts, error_msg="AI error")
    with tabs[5]: safe_exec(render_stats_tab, processed, ai_opts, error_msg="Stats error")
    with tabs[6]: safe_exec(render_health_tab, processed, ai_opts, error_msg="Health error")
    with tabs[7]: safe_exec(render_compare_tab, processed, ai_opts, error_msg="Compare error")
    with tabs[8]: safe_exec(render_buysell_tab, processed, ai_opts, error_msg="BuySell error")
    with tabs[9]: safe_exec(render_export_tab, processed, error_msg="Export error")
    with tabs[10]: safe_exec(render_counterfactual_tab, processed, ai_opts, error_msg="Counterfactual error")
    with tabs[11]: safe_exec(render_epistemic_tab, processed, ai_opts, pred_opts, error_msg="Epistemic error")


def render_welcome():
    st.markdown(f'<div style="text-align:center;padding:2rem"><h2>{t("welcome_title")} 🧠 AI Native</h2><p>{t("welcome_desc")}</p></div>', unsafe_allow_html=True)
    st.markdown("""<div style="text-align:center;padding:1rem;background:linear-gradient(135deg,#1a1a2e,#16213e);border-radius:12px;margin:1rem 0">
    <h3 style="color:#6366f1">✨ v5 AI Native Edition - 全盘AI化</h3>
    <p style="color:#a5b4fc">每个功能模块都内置原生AI分析能力：K线AI研判 · 预测AI解读 · 统计AI报告 · 健康AI诊断 · 对比AI分析 · 买卖AI建议</p>
    </div>""", unsafe_allow_html=True)
    cols = st.columns(4)
    items = [("welcome_input","CSV/Excel/BibTeX/WoS/PDF/Word"),("welcome_core","NQ · DJ · CPH · AVI · AMI · AFGI"),
             ("welcome_pred","10+ Algorithms · Monte Carlo · AI"),("welcome_new","🧠 AI Native · Every Tab AI-Powered")]
    for col, (key, desc) in zip(cols, items):
        with col: st.markdown(f"### {t(key)}\n{desc}")
    st.info(t("sidebar_start"))


# ===== TAB: K-LINE + AI =====
def render_kline_tab(datasets, vis_opts, ai_opts):
    st.markdown(f'## 📈 K线图表 {_render_ai_badge()}', unsafe_allow_html=True)
    ct = st.radio(t("chart_type"), ["enhanced","classic"],
        format_func=lambda x: t("chart_enhanced") if x=="enhanced" else t("chart_classic"), horizontal=True)
    for name, df in datasets.items():
        st.markdown(f"### {name}")
        ai_signals_df = compute_ai_kline_signals(df)
        if ct == "enhanced":
            fig = safe_exec(plot_enhanced_candlestick, df, error_msg="K-line")
            if fig:
                if len(ai_signals_df) > 0:
                    buy_df = ai_signals_df[ai_signals_df["signal_type"] == "BUY"]
                    sell_df = ai_signals_df[ai_signals_df["signal_type"] == "SELL"]
                    if len(buy_df) > 0:
                        fig.add_trace(go.Scatter(x=buy_df["date"], y=buy_df["price"],
                            mode="markers+text", name="🧠 AI Buy",
                            marker=dict(symbol="triangle-up", size=14, color="#00ff88", line=dict(width=2, color="white")),
                            text=["AI买" for _ in range(len(buy_df))], textposition="bottom center",
                            textfont=dict(color="#00ff88", size=10),
                            hovertext=[f"AI买入信号\n原因: {r}" for r in buy_df["reason"]]), row=1, col=1)
                    if len(sell_df) > 0:
                        fig.add_trace(go.Scatter(x=sell_df["date"], y=sell_df["price"],
                            mode="markers+text", name="🧠 AI Sell",
                            marker=dict(symbol="triangle-down", size=14, color="#ff4444", line=dict(width=2, color="white")),
                            text=["AI卖" for _ in range(len(sell_df))], textposition="top center",
                            textfont=dict(color="#ff4444", size=10),
                            hovertext=[f"AI卖出信号\n原因: {r}" for r in sell_df["reason"]]), row=1, col=1)
                st.plotly_chart(fig, use_container_width=True)
        else:
            fig = safe_exec(plot_dashboard, {name:df}, vis_opts["show_subindices"],
                vis_opts["time_mode"], vis_opts["smooth_window"], vis_opts["tech_indicators"], error_msg="Classic")
            if fig: st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.markdown("### 🧠 AI 综合信号面板")
    for name, df in datasets.items():
        signals = _compute_signals(df)
        _render_signal_cards(signals)
    st.subheader(t("current_indices"))
    for name, df in datasets.items():
        mc = st.columns(6)
        for i, (lbl, col) in enumerate([("综合","total"),("NQ","NQ"),("DJ","DJ"),("CPH","CPH"),("AVI","AVI"),("AMI","AMI")]):
            if col in df.columns and len(df) > 0:
                cur = float(df[col].iloc[-1])
                prev = float(df[col].iloc[-2]) if len(df) > 1 else cur
                mc[i].metric(lbl, f"{cur:.2f}", f"{cur-prev:+.2f}")
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 AI深度K线分析", type="primary", key="ai_kline_btn"):
            df = list(datasets.values())[0]
            signals = _compute_signals(df)
            prompt = build_kline_ai_prompt(df, signals, st.session_state.lang)
            _run_ai(prompt, ai_opts, "ai_kline_result")
    else:
        st.info("💡 连接AI后端（侧栏配置Ollama/API）后可获得AI深度K线分析")
    _render_ai_result("ai_kline_result")


# ===== TAB: ADVANCED CHARTS + AI =====
def render_adv_charts_tab(datasets, ai_opts):
    st.markdown(f'## 📊 高级图表分析 {_render_ai_badge()}', unsafe_allow_html=True)
    if not datasets: return st.warning(t("err_no_data"))
    df = datasets[st.selectbox(t("select_dataset"), list(datasets.keys()), key="adv_ds")]
    charts = {
        t("cat_distribution"): {t("histogram"): plot_distribution_histogram, t("boxplot"): lambda d: plot_box_violin(d, plot_type="both")},
        t("cat_composition"): {t("pie_chart"): plot_composition_pie, t("rose_chart"): plot_nightingale_rose, t("treemap"): plot_treemap},
        t("cat_correlation"): {t("heatmap"): plot_correlation_heatmap, t("scatter_matrix"): plot_scatter_matrix},
        t("cat_multi"): {t("radar_chart"): plot_radar_chart, t("parallel_coords"): plot_parallel_coordinates},
        t("cat_timeseries"): {t("waterfall"): plot_waterfall, t("seasonality"): plot_seasonality,
            "📈 Cumulative": plot_cumulative_returns, "📊 Sharpe": plot_rolling_sharpe},
        t("cat_risk"): {t("drawdown"): plot_drawdown, t("volatility_cone"): plot_volatility_cone},
    }
    c1, c2 = st.columns([1, 3])
    with c1:
        cat = st.radio(t("category"), list(charts.keys()))
        chart_name = st.radio(t("chart"), list(charts[cat].keys()))
    with c2:
        fig = safe_exec(charts[cat][chart_name], df, error_msg=t("err_chart_fail", chart_name))
        if fig: st.plotly_chart(fig, use_container_width=True)
    if _ai_available(ai_opts):
        if st.button("🧠 AI解读此图表", key="ai_adv_chart_btn"):
            stats = {col: _basic_stats(df[col]) for col in ["total","NQ","DJ","CPH","AVI","AMI"] if col in df.columns}
            lang = st.session_state.lang
            prompt = f"""你是数据可视化专家。用户正在查看「{cat}」类别的「{chart_name}」图表。
数据概要: {len(df)}条记录
各指标统计: {stats}
请解读这张图表可能展示的关键信息:
1. 📊 图表核心发现
2. 🔍 需要注意的异常模式
3. 💡 深层含义与建议""" if lang == "zh" else f"""Interpret the '{chart_name}' chart in '{cat}' category. Data: {len(df)} records, Stats: {stats}. Give: 1) Core findings 2) Anomalies 3) Implications"""
            _run_ai(prompt, ai_opts, "ai_advchart_result")
    _render_ai_result("ai_advchart_result")


# ===== TAB: PREDICTION + AI =====
def render_pred_tab(datasets, pred_opts, ai_opts):
    st.markdown(f'## 🔮 预测分析 {_render_ai_badge()}', unsafe_allow_html=True)
    if not datasets: return st.warning(t("err_no_data"))
    df = datasets[st.selectbox(t("select_dataset"), list(datasets.keys()), key="pred_ds")]
    pt = st.radio(t("pred_type"), ["basic","advanced"],
        format_func=lambda x: t("pred_basic") if x=="basic" else t("pred_advanced"), horizontal=True)
    if pt == "basic":
        if st.button(t("btn_basic_pred"), type="primary"):
            with st.spinner(t("computing")):
                predictor = AcademicStockPredictor(df)
                preds = {}
                for tgt in pred_opts["targets"]:
                    if tgt in df.columns:
                        try: preds[tgt] = predictor.predict(tgt, pred_opts["periods"], pred_opts["method"], pred_opts["confidence"])
                        except: pass
                st.session_state.predictions = preds
                st.session_state.trend_analysis = predictor.get_trend_analysis()
                st.session_state.show_predictions = True
                st.success(t("done"))
    else:
        adv_methods = [("ensemble_advanced",t("adv_ensemble")),("lifecycle",t("adv_lifecycle")),
            ("divergence",t("adv_divergence")),("breakout",t("adv_breakout")),
            ("monte_carlo",t("adv_monte_carlo")),("grey",t("adv_grey")),
            ("markov",t("adv_markov")),("multifactor",t("adv_multifactor"))]
        adv_m = st.selectbox("Method", adv_methods, format_func=lambda x: x[1])
        if st.button(t("btn_adv_pred"), type="primary"):
            with st.spinner(t("computing")):
                adv = AdvancedPredictor(df)
                mm = {"ensemble_advanced":adv.ensemble_advanced_prediction,"lifecycle":adv.lifecycle_prediction,
                      "divergence":adv.divergence_prediction,"breakout":adv.breakout_prediction,
                      "monte_carlo":adv.monte_carlo_prediction,"grey":adv.grey_prediction,
                      "markov":adv.markov_prediction,"multifactor":adv.multifactor_prediction}
                try:
                    pred = mm[adv_m[0]](pred_opts["periods"])
                    st.session_state.adv_predictions = {adv_m[0]: pred}
                    st.session_state.signals = adv.generate_signals()
                    st.success(t("done"))
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
    if st.session_state.get("show_predictions") and st.session_state.predictions:
        _show_basic_preds(df, st.session_state.predictions, st.session_state.trend_analysis)
    if st.session_state.get("adv_predictions"):
        _show_adv_preds(df, st.session_state.adv_predictions, st.session_state.get("signals", {}))
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 AI深度预测解读", type="primary", key="ai_pred_btn"):
            prompt = build_prediction_ai_prompt(df, st.session_state.get("predictions", {}),
                st.session_state.get("adv_predictions", {}), st.session_state.lang)
            _run_ai(prompt, ai_opts, "ai_pred_result")
    else:
        st.info("💡 连接AI后可获得AI预测深度解读")
    _render_ai_result("ai_pred_result")


def _show_basic_preds(df, predictions, trend_analysis):
    st.markdown("---")
    st.subheader(t("trend_analysis"))
    if trend_analysis:
        cols = st.columns(min(len(trend_analysis), 4))
        for i, (cn, a) in enumerate(trend_analysis.items()):
            if isinstance(a, dict) and "short_trend" in a:
                with cols[i % len(cols)]:
                    emoji = {"上升":"📈","下降":"📉","平稳":"➡️"}.get(a["short_trend"], "❓")
                    tt = a["short_trend"]
                    if not get_i18n().is_zh:
                        tt = {"上升":"Rising","下降":"Falling","平稳":"Stable"}.get(tt, tt)
                    st.metric(f"{cn} {emoji}", tt, a["short_change"])
    st.subheader(t("pred_charts"))
    fig = make_subplots(rows=len(predictions), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for i, (tgt, pred) in enumerate(predictions.items(), 1):
        fig.add_trace(go.Scatter(x=df["date"], y=df[tgt], name=f"{tgt} {t('historical')}", line=dict(color="#00ffaa")), row=i, col=1)
        fig.add_trace(go.Scatter(x=pred.dates, y=pred.values, name=f"{tgt} {t('forecast')}", line=dict(color="#ffaa00", dash="dash")), row=i, col=1)
        fig.add_trace(go.Scatter(x=list(pred.dates)+list(pred.dates[::-1]),
            y=list(pred.upper_bound)+list(pred.lower_bound[::-1]),
            fill="toself", fillcolor="rgba(255,170,0,0.2)", line=dict(color="rgba(0,0,0,0)"), name="CI"), row=i, col=1)
    fig.update_layout(height=250*len(predictions), template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)


def _show_adv_preds(df, adv_predictions, signals):
    st.markdown("---")
    st.subheader(t("adv_results"))
    for method, pred in adv_predictions.items():
        st.markdown(f"### Method: {method}")
        for ins in pred.insights:
            st.markdown(f"- {ins}")
        ri = "🟢" if pred.risk_score < 40 else "🟡" if pred.risk_score < 70 else "🔴"
        st.markdown(f"**{t('risk_score')}:** {ri} {pred.risk_score:.0f}/100")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["date"], y=df["total"], name=t("historical"), line=dict(color="#00ffaa")))
        fig.add_trace(go.Scatter(x=pred.dates, y=pred.values, name=t("forecast"), line=dict(color="#ffaa00", dash="dash")))
        fig.add_trace(go.Scatter(x=list(pred.dates)+list(pred.dates[::-1]),
            y=list(pred.upper_bound)+list(pred.lower_bound[::-1]),
            fill="toself", fillcolor="rgba(255,170,0,0.2)", line=dict(color="rgba(0,0,0,0)"), name="CI"))
        fig.update_layout(template="plotly_dark", height=400, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    if signals:
        st.subheader(t("trade_signals"))
        sc = st.columns(len(signals))
        for i, (nm, (desc, sig)) in enumerate(signals.items()):
            with sc[i]:
                color = "signal-buy" if "涨" in sig.value else "signal-sell" if "跌" in sig.value else "signal-hold"
                st.markdown(f"**{nm}**<br><span class='{color}'>{sig.value}</span><br>{desc}", unsafe_allow_html=True)


# ===== TAB: DATA + AI =====
def render_data_tab(datasets, ai_opts):
    st.markdown(f'## 📋 数据表格 {_render_ai_badge()}', unsafe_allow_html=True)
    for name, df in datasets.items():
        with st.expander(f"📊 {name}", expanded=True):
            dc = [c for c in ["date","p","total","NQ","DJ","CPH","AVI","AMI"] if c in df.columns]
            cols = st.multiselect(t("show_cols"), df.columns.tolist(), default=dc, key=f"cols_{name}")
            if cols: st.dataframe(df[cols], use_container_width=True, height=400)
            st.download_button(t("download_csv"), df.to_csv(index=False), f"{name}.csv", "text/csv")
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 AI智能数据分析", type="primary", key="ai_data_btn"):
            df = list(datasets.values())[0]
            prompt = build_data_ai_prompt(df, st.session_state.lang)
            _run_ai(prompt, ai_opts, "ai_data_result")
    _render_ai_result("ai_data_result")


# ===== TAB: AI CENTER =====
def render_ai_tab(datasets, ai_opts):
    st.subheader("🧠 AI 分析中心")
    if not datasets: return st.warning(t("err_no_data"))
    df = datasets[st.selectbox(t("select_dataset"), list(datasets.keys()), key="ai_ds")]
    at_map = {"trend":t("ai_trend"),"prediction":t("ai_prediction"),"comprehensive":t("ai_comprehensive"),"custom":t("ai_custom")}
    at = st.radio("Type", list(at_map.keys()), format_func=lambda x: at_map[x], horizontal=True)
    custom_q = st.text_area(t("ai_question"), placeholder=t("ai_placeholder")) if at == "custom" else ""
    if st.button(t("btn_ai_analyze"), type="primary"):
        if ai_opts["mode"] == "api" and not ai_opts.get("api_key"):
            return st.error("Please enter API Key")
        if ai_opts["mode"] == "ollama" and not ai_opts.get("ollama_model"):
            return st.error("Please select model")
        prompt = _build_prompt(df, at, custom_q, st.session_state.get("predictions"), st.session_state.get("adv_predictions"))
        with st.spinner(t("ai_thinking")):
            response = call_ai(prompt, **ai_opts)
            st.session_state.ai_response = response
    if st.session_state.get("ai_response"):
        st.markdown(f"### {t('ai_result')}")
        st.markdown(st.session_state.ai_response)


def _build_prompt(df, at, custom_q, preds, adv_preds):
    lang = get_i18n().lang
    stats = df.describe().to_string()
    recent = df.tail(5).to_string()
    if lang == "zh":
        base = f"你是学术计量学专家。数据{len(df)}条。\n统计:\n{stats}\n最近:\n{recent}\n指标:NQ(创新),DJ(稳健),CPH(泡沫),AVI(波动),AMI(动量)\n"
    else:
        base = f"You are a bibliometrics expert. Data: {len(df)} records.\nStats:\n{stats}\nRecent:\n{recent}\nIndices:NQ(Innovation),DJ(Robustness),CPH(Bubble),AVI(Volatility),AMI(Momentum)\n"
    suffixes = {"trend": "\n分析趋势。" if lang=="zh" else "\nAnalyze trends.",
                "prediction": f"\n预测:{preds}\n解读。" if lang=="zh" else f"\nPredictions:{preds}\nInterpret.",
                "comprehensive": "\n综合报告。" if lang=="zh" else "\nComprehensive report.",
                "custom": f"\n{custom_q}"}
    return base + suffixes.get(at, "")


# ===== TAB: STATS + AI =====
def render_stats_tab(datasets, ai_opts):
    st.markdown(f'## 📊 统计报告 {_render_ai_badge()}', unsafe_allow_html=True)
    for name, df in datasets.items():
        st.markdown(f"### {name}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{t('desc_stats')}**")
            nc = [c for c in ["total","NQ","DJ","CPH","p","c"] if c in df.columns]
            if nc: st.dataframe(df[nc].describe(), use_container_width=True)
        with c2:
            st.markdown(f"**{t('corr_matrix')}**")
            cc = [c for c in ["NQ","DJ","CPH","AVI","AMI"] if c in df.columns]
            if len(cc) >= 2:
                corr = df[cc].corr()
                fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale="RdBu", zmid=0,
                    text=np.round(corr.values, 2), texttemplate='%{text}'))
                fig.update_layout(height=350, template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
        mc = st.columns(5)
        if "total" in df.columns:
            s = df["total"]
            mc[0].metric("Mean/均值", f"{s.mean():.2f}")
            mc[1].metric("Std/标准差", f"{s.std():.2f}")
            mc[2].metric("Min", f"{s.min():.2f}")
            mc[3].metric("Max", f"{s.max():.2f}")
            mc[4].metric("CV%", f"{s.std()/(s.mean()+1e-6)*100:.1f}%")
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 生成AI统计报告", type="primary", key="ai_stats_btn"):
            df = list(datasets.values())[0]
            prompt = build_stats_ai_prompt(df, st.session_state.lang)
            _run_ai(prompt, ai_opts, "ai_stats_result")
    else:
        st.info("💡 连接AI后可自动生成AI统计分析报告")
    _render_ai_result("ai_stats_result")


# ===== TAB: HEALTH + AI =====
def render_health_tab(datasets, ai_opts):
    st.markdown(f'## 🏥 数据健康 {_render_ai_badge()}', unsafe_allow_html=True)
    if not datasets: return st.warning(t("err_no_data"))
    for name, df in datasets.items():
        st.markdown(f"### {name}")
        health = compute_health_scores(df)
        sc = st.columns(4)
        def hc(v): return "health-good" if v > 80 else "health-warn" if v > 50 else "health-bad"
        for col, (lbl, val) in zip(sc, [(t("health_score"), health["overall"]), (t("completeness"), health["completeness"]),
                                         (t("consistency"), health["consistency"]), (t("timeliness"), health["timeliness"])]):
            with col:
                st.markdown(f"<h3 class='{hc(val)}'>{val:.0f}/100</h3><p>{lbl}</p>", unsafe_allow_html=True)
        fig = safe_exec(plot_data_health_dashboard, df, error_msg="Health chart")
        if fig: st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 AI数据健康诊断", type="primary", key="ai_health_btn"):
            df = list(datasets.values())[0]
            health = compute_health_scores(df)
            prompt = build_health_ai_prompt(df, health, st.session_state.lang)
            _run_ai(prompt, ai_opts, "ai_health_result")
    else:
        st.info("💡 连接AI后可获得AI数据健康诊断报告")
    _render_ai_result("ai_health_result")


# ===== TAB: COMPARE + AI =====
def render_compare_tab(datasets, ai_opts):
    st.markdown(f'## 🔄 对比分析 {_render_ai_badge()}', unsafe_allow_html=True)
    if len(datasets) < 2:
        st.info("Upload 2+ datasets / 上传2个以上数据集")
        if datasets:
            for name, df in datasets.items():
                cc = [c for c in ["total","NQ","DJ","CPH"] if c in df.columns]
                if cc: st.dataframe(df[cc].describe(), use_container_width=True)
            if _ai_available(ai_opts) and st.button("🧠 AI单数据集分析", key="ai_compare_single"):
                prompt = build_stats_ai_prompt(list(datasets.values())[0], st.session_state.lang)
                _run_ai(prompt, ai_opts, "ai_compare_result")
            _render_ai_result("ai_compare_result")
        return
    fig = go.Figure()
    colors = ["#00ffaa","#ff5555","#55ff77","#ffdd55","#aa00ff"]
    for i, (name, df) in enumerate(datasets.items()):
        if "total" in df.columns:
            fig.add_trace(go.Scatter(x=df["date"], y=df["total"], name=name, line=dict(color=colors[i%len(colors)])))
    fig.update_layout(title="Multi-field/多领域对比", template="plotly_dark", height=500, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    fig2 = go.Figure()
    cats = ["NQ","DJ","100-CPH","Stability","Momentum"]
    for i, (name, df) in enumerate(datasets.items()):
        if not len(df): continue
        last = df.iloc[-1]
        vals = [float(last.get("NQ",50)), float(last.get("DJ",50)), 100-float(last.get("CPH",50)),
                max(0,100-float(last.get("AVI",10))*2), float(last.get("AMI",50))]
        fig2.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]], fill='toself',
            name=name, opacity=0.3, line_color=colors[i%len(colors)]))
    fig2.update_layout(title="Radar/雷达对比", template="plotly_dark", height=500, polar=dict(radialaxis=dict(range=[0,100])))
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 AI对比分析", type="primary", key="ai_compare_btn"):
            prompt = build_compare_ai_prompt(datasets, st.session_state.lang)
            _run_ai(prompt, ai_opts, "ai_compare_result")
    _render_ai_result("ai_compare_result")


# ===== TAB: BUY/SELL AI (NEW) =====
def render_buysell_tab(datasets, ai_opts):
    st.markdown(f'<h2>💰 AI 买卖信号中心 {_render_ai_badge()}</h2>', unsafe_allow_html=True)
    if not datasets: return st.warning(t("err_no_data"))
    df = datasets[st.selectbox("选择数据集 / Select Dataset", list(datasets.keys()), key="bs_ds")]
    signals = _compute_signals(df)
    _render_signal_cards(signals)
    st.markdown("---")
    st.markdown("### 📈 AI买卖标注K线图")
    ai_signals_df = compute_ai_kline_signals(df)
    fig = go.Figure()
    if "total" in df.columns:
        fig.add_trace(go.Scatter(x=df["date"], y=df["total"], name="综合指数", line=dict(color="#00ffaa", width=2)))
        if len(df) >= 5:
            ma5 = df["total"].rolling(5, min_periods=1).mean()
            ma20 = df["total"].rolling(20, min_periods=1).mean()
            fig.add_trace(go.Scatter(x=df["date"], y=ma5, name="MA5", line=dict(color="#ffff00", width=1, dash="dot")))
            fig.add_trace(go.Scatter(x=df["date"], y=ma20, name="MA20", line=dict(color="#ff00ff", width=1, dash="dot")))
        if len(ai_signals_df) > 0:
            buy_df = ai_signals_df[ai_signals_df["signal_type"] == "BUY"]
            sell_df = ai_signals_df[ai_signals_df["signal_type"] == "SELL"]
            if len(buy_df) > 0:
                fig.add_trace(go.Scatter(x=buy_df["date"], y=buy_df["price"], mode="markers",
                    name="🧠 AI买入", marker=dict(symbol="triangle-up", size=16, color="#00ff88", line=dict(width=2, color="white")),
                    hovertext=[f"🧠 AI买入\n原因: {r}\n价格: {p:.2f}" for r, p in zip(buy_df["reason"], buy_df["price"])], hoverinfo="text"))
            if len(sell_df) > 0:
                fig.add_trace(go.Scatter(x=sell_df["date"], y=sell_df["price"], mode="markers",
                    name="🧠 AI卖出", marker=dict(symbol="triangle-down", size=16, color="#ff4444", line=dict(width=2, color="white")),
                    hovertext=[f"🧠 AI卖出\n原因: {r}\n价格: {p:.2f}" for r, p in zip(sell_df["reason"], sell_df["price"])], hoverinfo="text"))
    fig.update_layout(template="plotly_dark", height=500, hovermode="x unified", title="🧠 AI 买卖信号标注图")
    st.plotly_chart(fig, use_container_width=True)
    if len(ai_signals_df) > 0:
        c1, c2, c3 = st.columns(3)
        n_buy = len(ai_signals_df[ai_signals_df["signal_type"] == "BUY"])
        n_sell = len(ai_signals_df[ai_signals_df["signal_type"] == "SELL"])
        c1.metric("🟢 买入信号", n_buy)
        c2.metric("🔴 卖出信号", n_sell)
        c3.metric("📊 信号比率", f"{n_buy}:{n_sell}")
        st.markdown("### 📋 最近信号明细")
        display_df = ai_signals_df.tail(20).copy()
        display_df["date"] = pd.to_datetime(display_df["date"]).dt.strftime("%Y-%m-%d")
        display_df.columns = ["日期", "信号", "价格", "原因", "强度"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("当前数据量不足以生成AI买卖信号（至少需要20个数据点）")
    st.markdown("---")
    if _ai_available(ai_opts):
        if st.button("🧠 获取AI深度买卖策略", type="primary", key="ai_buysell_btn", use_container_width=True):
            prompt = build_buysell_ai_prompt(df, signals, st.session_state.get("predictions", {}), st.session_state.lang)
            response = _run_ai(prompt, ai_opts, "ai_buysell_result")
            # ===== Epistemic wrapper =====
            try:
                result = produce_analysis_result(
                    df=df, conclusion_text=response or "", analysis_type="signal",
                    target_field="total", signals=signals,
                    predictions=st.session_state.get("predictions"),
                )
                st.session_state.last_analysis_result = result
                # Track analysis history for inertia/silent-failure detection
                hist = st.session_state.get("analysis_history", [])
                hist.append(result.to_dict())
                st.session_state.analysis_history = hist[-20:]  # keep last 20
            except Exception:
                pass
    else:
        st.info("💡 连接AI后端可获得完整的AI买卖策略建议")
    _render_ai_result("ai_buysell_result")
    # Show epistemic panel for last analysis
    if st.session_state.get("last_analysis_result"):
        st.markdown("---")
        st.markdown("### 🛡️ 认知审计面板 / Epistemic Audit Panel")
        render_analysis_result(st.session_state.last_analysis_result)


# ===== TAB: EPISTEMIC INTEGRITY =====
def render_epistemic_tab(datasets, ai_opts, pred_opts):
    st.markdown("""<h2>🛡️ 认知完整性面板 / Epistemic Integrity Dashboard</h2>
    <p style="color:#a5b4fc">系统级不确定性、证据强度、模型分歧、反对者检测、脆弱性分析、指标疲劳、历史盲测</p>""", unsafe_allow_html=True)

    if not datasets:
        return st.warning("请先上传数据 / Please upload data first")

    df = datasets[st.selectbox("选择数据集 / Select Dataset", list(datasets.keys()), key="ep_ds")]

    # ------------------------------------------------------------------
    # §6 Metric Fatigue (auto-detected)
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 📉 指标疲劳检测 / Metric Fatigue Detector")
    st.caption("自动检测 — 无需手动触发 / Automatic detection — no manual trigger needed")
    fatigue = st.session_state.get("metric_fatigue_report")
    if fatigue is None:
        try:
            fatigue = detect_metric_fatigue(df)
            st.session_state.metric_fatigue_report = fatigue
        except Exception as e:
            st.error(f"Metric fatigue detection failed: {e}")
    if fatigue:
        render_metric_fatigue(fatigue)

    # ------------------------------------------------------------------
    # §1-§3, §7-§8: On-demand unified analysis
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 🔍 统一认知审计 / Unified Epistemic Audit")
    st.caption("运行完整的认知审计: 不确定性 → 证据强度 → 模型分歧 → 反对者检测 → 拒答检查")

    if st.button("🛡️ 运行认知审计 / Run Epistemic Audit", type="primary", key="ep_audit_btn"):
        with st.spinner("🔍 Running epistemic audit..."):
            signals = _compute_signals(df)
            preds = st.session_state.get("predictions")
            result = produce_analysis_result(
                df=df,
                conclusion_text=f"综合信号: {signals.get('overall', 'N/A')} (置信度: {signals.get('confidence', 0):.0%})",
                analysis_type="signal",
                target_field="total",
                signals=signals,
                predictions=preds,
            )
            st.session_state.last_analysis_result = result
            # Track analysis history
            hist = st.session_state.get("analysis_history", [])
            hist.append(result.to_dict())
            st.session_state.analysis_history = hist[-20:]
        st.success("✅ 审计完成 / Audit complete")

    if st.session_state.get("last_analysis_result"):
        render_analysis_result(st.session_state.last_analysis_result)

        # Export buttons
        result = st.session_state.last_analysis_result
        col1, col2 = st.columns(2)
        with col1:
            json_str = export_analysis_result(result, "json")
            st.download_button("📥 导出JSON", json_str, "epistemic_audit.json", "application/json", key="ep_json")
        with col2:
            md_str = export_analysis_result(result, "markdown")
            st.download_button("📥 导出Markdown", md_str, "epistemic_audit.md", "text/markdown", key="ep_md")

    # ------------------------------------------------------------------
    # §4: Time-Rewind Blind Test
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## ⏪ 时间回放盲测 / Time-Rewind Blind Test")
    st.caption("随机选取历史时间点，仅使用截止前数据运行预测，与真实结果对比")

    bt_col1, bt_col2, bt_col3 = st.columns(3)
    with bt_col1:
        n_tests = st.slider("盲测次数 / Test count", 3, 20, 5, key="bt_n")
    with bt_col2:
        horizon = st.slider("预测步长 / Horizon", 2, 10, 5, key="bt_h")
    with bt_col3:
        bt_seed = st.number_input("随机种子 / Seed", value=42, key="bt_seed")

    if st.button("⏪ 运行盲测 / Run Blind Test", type="primary", key="bt_btn"):
        if len(df) < 20:
            st.error("数据量不足（至少需要20条） / Not enough data (need 20+)")
        else:
            with st.spinner("⏪ Running blind tests..."):
                suite = run_blind_test_suite(
                    df, target_col="total", n_tests=n_tests,
                    horizon=horizon, random_seed=bt_seed,
                )
                st.session_state.blind_test_suite = suite

    if st.session_state.get("blind_test_suite"):
        render_blind_test_results(st.session_state.blind_test_suite)

    # ------------------------------------------------------------------
    # §5: System Fragility Map
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 🗺️ 系统脆弱性分析 / System Fragility Map")
    st.caption("模拟删除结构性节点，评估系统对关键数据点的敏感度")

    frag_col1, frag_col2 = st.columns(2)
    with frag_col1:
        frag_n = st.slider("采样节点数 / Sample size", 5, min(len(df), 30), min(15, len(df)), key="frag_n")
    with frag_col2:
        frag_seed = st.number_input("种子 / Seed", value=42, key="frag_seed")

    if st.button("🗺️ 运行脆弱性分析 / Run Fragility Analysis", type="primary", key="frag_btn"):
        if len(df) < 6:
            st.error("数据量不足 / Not enough data")
        else:
            with st.spinner("🗺️ Computing fragility map..."):
                fmap = compute_fragility_map(df, sample_size=frag_n, random_seed=frag_seed)
                st.session_state.fragility_map = fmap

    if st.session_state.get("fragility_map"):
        render_fragility_map(st.session_state.fragility_map)

    # ------------------------------------------------------------------
    # §10-§16: System Health / Meta-Monitoring Dashboard
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 🩺 系统自检 / System Health Meta-Monitor")
    st.caption("§10 错误归因 · §11 决策惯性 · §12 假设漂移 · §13 静默失败 · §14 跨模块一致性 · §15 推理快照 · §16 自检点")

    # Module toggle controls
    with st.expander("⚙️ 模块开关 / Module Toggles", expanded=False):
        st.caption("每个模块可单独关闭。关闭后的影响说明将实时显示。/ Each module can be individually disabled.")
        enabled = st.session_state.get("system_health_enabled", {})
        toggle_cols = st.columns(3)
        module_names = [
            ("bug_attribution", "§10 错误归因"),
            ("inertia", "§11 决策惯性"),
            ("assumption_drift", "§12 假设漂移"),
            ("silent_failure", "§13 静默失败"),
            ("meta_consistency", "§14 跨模块一致性"),
            ("snapshot", "§15 推理快照"),
        ]
        for i, (key, label) in enumerate(module_names):
            with toggle_cols[i % 3]:
                was_on = enabled.get(key, True)
                enabled[key] = st.checkbox(label, value=was_on, key=f"sh_{key}")
                if not enabled[key]:
                    st.caption(f"⚠️ {describe_disabled_impact(key)[:60]}...")
        st.session_state.system_health_enabled = enabled

    if st.button("🩺 运行系统自检 / Run System Health Scan", type="primary", key="sh_btn"):
        with st.spinner("🩺 Scanning system health..."):
            health = run_full_system_health(
                df=df,
                result=st.session_state.get("last_analysis_result"),
                analysis_history=st.session_state.get("analysis_history", []),
                enabled_modules=st.session_state.get("system_health_enabled", {}),
            )
            st.session_state.system_health_report = health
        st.success("✅ 系统自检完成 / System health scan complete")

    if st.session_state.get("system_health_report"):
        render_system_health(st.session_state.system_health_report)

    # §16 Self-Check tool
    with st.expander("🔧 §16 新功能自检工具 / Feature Self-Check Tool", expanded=False):
        st.caption("在合并新功能前，运行此自检确保不违反系统原则")
        sc_name = st.text_input("模块名称 / Module name", key="sc_name")
        sc_desc = st.text_input("模块描述 / Module description", key="sc_desc")
        if st.button("🔍 运行自检 / Run Self-Check", key="sc_btn") and sc_name:
            sc_report = run_self_check(sc_name, sc_desc)
            render_self_check(sc_report)

    # ------------------------------------------------------------------
    # System boundary disclaimer
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("""<div style="background:rgba(99,102,241,0.1); border:1px solid #6366f1;
        border-radius:8px; padding:1rem; margin:1rem 0">
    <h4>⚠️ 系统边界声明 / System Boundary Disclaimer</h4>
    <ul>
    <li>本系统所有分析基于历史数据的统计模式，<b>不构成</b>任何投资建议</li>
    <li>所有指标权重为经验设定，未经独立实证验证</li>
    <li>系统无法检测数据本身的采集偏差或系统性遗漏</li>
    <li>当系统选择「拒答」时，这本身就是一种有效的分析输出</li>
    <li>All analyses are based on statistical patterns in historical data — <b>not</b> investment advice</li>
    <li>Index weights are heuristic, not independently validated</li>
    <li>The system cannot detect data collection bias or systematic omissions</li>
    <li>When the system refuses to answer, that refusal IS a valid analytical output</li>
    </ul></div>""", unsafe_allow_html=True)


# ===== TAB: EXPORT =====
def render_export_tab(datasets):
    st.subheader(t("export_title"))
    if not datasets: return st.warning(t("err_no_data"))
    for name, df in datasets.items():
        st.markdown(f"### {name}")
        st.download_button(t("btn_export_csv"), df.to_csv(index=False), f"{name}_full.csv", "text/csv", key=f"csv_{name}")
        if st.button(t("btn_export_html"), key=f"html_{name}"):
            html = _gen_html(name, df)
            st.download_button("⬇️ Download HTML", html, f"{name}_report.html", "text/html", key=f"htmldl_{name}")
        ai_keys = ["ai_kline_result", "ai_pred_result", "ai_stats_result", "ai_health_result",
                    "ai_compare_result", "ai_buysell_result", "ai_advchart_result", "ai_data_result"]
        ai_reports = {k: st.session_state.get(k, "") for k in ai_keys if st.session_state.get(k)}
        if ai_reports:
            st.markdown(f"### 🧠 导出AI分析报告")
            full_report = f"# 🧠 AI分析报告 - {name}\n\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            titles = {"ai_kline_result": "K线AI分析", "ai_pred_result": "预测AI解读",
                      "ai_stats_result": "统计AI报告", "ai_health_result": "健康AI诊断",
                      "ai_compare_result": "对比AI分析", "ai_buysell_result": "买卖AI策略",
                      "ai_advchart_result": "图表AI解读", "ai_data_result": "数据AI分析"}
            for k, content in ai_reports.items():
                full_report += f"\n\n---\n## {titles.get(k, k)}\n\n{content}\n"
            # Append epistemic audit if available
            if st.session_state.get("last_analysis_result"):
                full_report += "\n\n---\n## 🛡️ 认知审计报告 / Epistemic Audit\n\n"
                full_report += export_analysis_result(st.session_state.last_analysis_result, "markdown")
            # Append system health report if available
            if st.session_state.get("system_health_report"):
                import json
                full_report += "\n\n---\n## 🩺 系统自检报告 / System Health Report\n\n"
                full_report += f"```json\n{json.dumps(st.session_state.system_health_report.to_dict(), ensure_ascii=False, indent=2, default=str)}\n```\n"
            st.download_button("📥 下载全部AI报告 (Markdown)", full_report,
                f"{name}_ai_reports.md", "text/markdown", key=f"aimd_{name}")


def _gen_html(name, df):
    stats = df.describe().to_html() if len(df) > 0 else "<p>No data</p>"
    last = df.iloc[-1] if len(df) > 0 else pd.Series()
    idx_html = ""
    for col in ["total","NQ","DJ","CPH","AVI","AMI"]:
        if col in df.columns:
            idx_html += f"<div class='m'><h3>{col}</h3><p>{float(last.get(col,0)):.2f}</p></div>"
    ai_reports_html = ""
    ai_keys = ["ai_kline_result", "ai_pred_result", "ai_stats_result", "ai_health_result", "ai_buysell_result"]
    for k in ai_keys:
        content = st.session_state.get(k, "")
        if content:
            title = {"ai_kline_result":"K线AI","ai_pred_result":"预测AI","ai_stats_result":"统计AI",
                     "ai_health_result":"健康AI","ai_buysell_result":"买卖AI"}.get(k, k)
            ai_reports_html += f"<h2>🧠 {title}</h2><div style='white-space:pre-wrap'>{content}</div>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{name} AI Report</title>
<style>body{{font-family:sans-serif;max-width:1200px;margin:0 auto;padding:2rem;background:#0d1117;color:#c9d1d9}}
h1{{background:linear-gradient(90deg,#6366f1,#8b5cf6);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #30363d;padding:8px;text-align:right}}
th{{background:#161b22}}.ms{{display:flex;gap:1rem;flex-wrap:wrap}}.m{{background:#161b22;padding:1rem;
border-radius:8px;border:1px solid #30363d;min-width:120px;text-align:center}}
.m h3{{margin:0;color:#6366f1}}.m p{{font-size:1.5rem;margin:.5rem 0 0}}</style></head>
<body><h1>🧠 {name} - AI Native Report</h1><p>{datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<h2>Current Indices</h2><div class="ms">{idx_html}</div>
<h2>Statistics</h2>{stats}{ai_reports_html}
<p>Records: {len(df)} | Range: {df['date'].min()} ~ {df['date'].max()}</p>
<p style="color:#8b949e;margin-top:2rem">Academic Stock Market v5 - AI Native Edition 🧠</p></body></html>"""


# ==================== ENTRY POINT ====================
def main():
    init_session_state()
    render_sidebar()
    vis_opts = render_vis_options()
    pred_opts = render_pred_options()
    ai_opts = render_ai_options()
    render_main(st.session_state.datasets, vis_opts, pred_opts, ai_opts)

if __name__ == "__main__":
    main()
