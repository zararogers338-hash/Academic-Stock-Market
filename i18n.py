# i18n.py - 中英双语国际化模块 / Bilingual Internationalization Module

from typing import Dict

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "app_title": {"zh": "📊 学术股市动态评估系统 v5", "en": "📊 Academic Stock Market System v5"},
    "welcome_title": {"zh": "👋 欢迎使用学术股市系统 v5", "en": "👋 Welcome to Academic Stock Market v5"},
    "welcome_desc": {"zh": "将学术研究动态转化为股市指数，洞察学术热点与趋势", "en": "Transform academic dynamics into stock indices, revealing hotspots & trends"},
    "lang_switch": {"zh": "🌐 Language / 语言", "en": "🌐 Language / 语言"},
    "sidebar_upload": {"zh": "📁 数据上传", "en": "📁 Data Upload"},
    "sidebar_upload_label": {"zh": "上传学术数据文件", "en": "Upload academic data files"},
    "sidebar_field_name": {"zh": "研究领域名称", "en": "Research Field Name"},
    "sidebar_parse_opts": {"zh": "⚙️ 解析选项", "en": "⚙️ Parse Options"},
    "monthly_agg": {"zh": "月度聚合", "en": "Monthly Agg."},
    "infer_missing": {"zh": "推断缺失", "en": "Infer Missing"},
    "auto_fix_ratio": {"zh": "自动修正比率", "en": "Auto Fix Ratio"},
    "random_seed": {"zh": "随机种子", "en": "Random Seed"},
    "btn_parse": {"zh": "🔄 解析数据", "en": "🔄 Parse Data"},
    "parsing": {"zh": "正在解析文件...", "en": "Parsing files..."},
    "parse_success": {"zh": "✅ 成功解析 {} 个文件", "en": "✅ Parsed {} file(s) successfully"},
    "parse_fail": {"zh": "❌ 未能解析任何有效数据", "en": "❌ No valid data parsed"},
    "upload_first": {"zh": "请先上传文件", "en": "Please upload files first"},
    "loaded_datasets": {"zh": "📊 已加载数据集", "en": "📊 Loaded Datasets"},
    "records": {"zh": "条记录", "en": "records"},
    "btn_clear": {"zh": "🗑️ 清空所有数据", "en": "🗑️ Clear All Data"},
    "vis_options": {"zh": "📈 可视化选项", "en": "📈 Visualization Options"},
    "show_subindices": {"zh": "显示子指数", "en": "Show Sub-indices"},
    "time_mode": {"zh": "时间轴模式", "en": "Time Axis Mode"},
    "time_auto": {"zh": "自动", "en": "Auto"},
    "time_calendar": {"zh": "日历时间", "en": "Calendar"},
    "time_paper": {"zh": "论文序列", "en": "Paper Seq."},
    "smooth_window": {"zh": "平滑窗口", "en": "Smooth Window"},
    "tech_indicators": {"zh": "技术指标", "en": "Technical Indicators"},
    "index_weights": {"zh": "⚖️ 指数权重", "en": "⚖️ Index Weights"},
    "custom_weights": {"zh": "自定义权重", "en": "Custom Weights"},
    "pred_settings": {"zh": "🔮 预测设置", "en": "🔮 Prediction Settings"},
    "pred_periods": {"zh": "预测期数", "en": "Forecast Periods"},
    "pred_method": {"zh": "基础预测方法", "en": "Base Method"},
    "confidence_level": {"zh": "置信水平", "en": "Confidence Level"},
    "pred_targets": {"zh": "预测目标", "en": "Forecast Targets"},
    "method_ensemble": {"zh": "📊 加权集成", "en": "📊 Weighted Ensemble"},
    "method_exp_smooth": {"zh": "📈 指数平滑", "en": "📈 Exp. Smoothing"},
    "method_linear": {"zh": "📏 线性趋势", "en": "📏 Linear Trend"},
    "method_momentum": {"zh": "🚀 动量预测", "en": "🚀 Momentum"},
    "method_arima": {"zh": "📉 类ARIMA", "en": "📉 ARIMA-like"},
    "btn_basic_pred": {"zh": "🚀 执行基础预测", "en": "🚀 Run Basic Prediction"},
    "btn_adv_pred": {"zh": "🚀 执行高级预测", "en": "🚀 Run Advanced Prediction"},
    "computing": {"zh": "计算中...", "en": "Computing..."},
    "done": {"zh": "✅ 完成", "en": "✅ Done"},
    "tab_kline": {"zh": "📈 K线图表", "en": "📈 Candlestick"},
    "tab_advanced": {"zh": "📊 高级分析", "en": "📊 Advanced"},
    "tab_prediction": {"zh": "🔮 预测分析", "en": "🔮 Prediction"},
    "tab_data": {"zh": "📋 数据表格", "en": "📋 Data Tables"},
    "tab_ai": {"zh": "🤖 AI分析", "en": "🤖 AI Analysis"},
    "tab_stats": {"zh": "📊 统计报告", "en": "📊 Statistics"},
    "tab_health": {"zh": "🏥 数据健康", "en": "🏥 Data Health"},
    "tab_compare": {"zh": "🔄 对比分析", "en": "🔄 Compare"},
    "tab_export": {"zh": "📥 导出报告", "en": "📥 Export"},
    "kline_title": {"zh": "📈 学术股市K线图", "en": "📈 Academic Stock K-line"},
    "chart_enhanced": {"zh": "🚀 增强版", "en": "🚀 Enhanced"},
    "chart_classic": {"zh": "📊 经典版", "en": "📊 Classic"},
    "chart_type": {"zh": "图表类型", "en": "Chart Type"},
    "current_indices": {"zh": "📊 当前指数", "en": "📊 Current Indices"},
    "composite": {"zh": "综合", "en": "Composite"},
    "adv_charts_title": {"zh": "📊 高级图表分析", "en": "📊 Advanced Chart Analysis"},
    "select_dataset": {"zh": "选择数据集", "en": "Select Dataset"},
    "cat_distribution": {"zh": "📊 分布", "en": "📊 Distribution"},
    "cat_composition": {"zh": "🥧 构成", "en": "🥧 Composition"},
    "cat_correlation": {"zh": "🔥 关系", "en": "🔥 Correlation"},
    "cat_multi": {"zh": "🎯 多维", "en": "🎯 Multi-dim"},
    "cat_timeseries": {"zh": "📈 时序", "en": "📈 Time Series"},
    "cat_risk": {"zh": "⚠️ 风险", "en": "⚠️ Risk"},
    "histogram": {"zh": "直方图", "en": "Histogram"},
    "boxplot": {"zh": "箱线图", "en": "Box/Violin"},
    "pie_chart": {"zh": "饼图", "en": "Pie Chart"},
    "rose_chart": {"zh": "玫瑰图", "en": "Rose Chart"},
    "treemap": {"zh": "树状图", "en": "Treemap"},
    "heatmap": {"zh": "热力图", "en": "Heatmap"},
    "scatter_matrix": {"zh": "散点矩阵", "en": "Scatter Matrix"},
    "radar_chart": {"zh": "雷达图", "en": "Radar Chart"},
    "parallel_coords": {"zh": "平行坐标", "en": "Parallel Coords"},
    "waterfall": {"zh": "瀑布图", "en": "Waterfall"},
    "seasonality": {"zh": "季节性", "en": "Seasonality"},
    "drawdown": {"zh": "回撤分析", "en": "Drawdown"},
    "volatility_cone": {"zh": "波动锥", "en": "Volatility Cone"},
    "category": {"zh": "类别", "en": "Category"},
    "chart": {"zh": "图表", "en": "Chart"},
    "pred_title": {"zh": "🔮 学术趋势预测", "en": "🔮 Academic Trend Prediction"},
    "pred_basic": {"zh": "📊 基础预测", "en": "📊 Basic Prediction"},
    "pred_advanced": {"zh": "🚀 高级预测", "en": "🚀 Advanced Prediction"},
    "pred_type": {"zh": "预测类型", "en": "Prediction Type"},
    "trend_analysis": {"zh": "📊 趋势分析", "en": "📊 Trend Analysis"},
    "pred_charts": {"zh": "🔮 预测图表", "en": "🔮 Prediction Charts"},
    "historical": {"zh": "历史", "en": "Historical"},
    "forecast": {"zh": "预测", "en": "Forecast"},
    "rising": {"zh": "上升", "en": "Rising"},
    "falling": {"zh": "下降", "en": "Falling"},
    "stable": {"zh": "平稳", "en": "Stable"},
    "adv_results": {"zh": "🚀 高级预测结果", "en": "🚀 Advanced Results"},
    "insights": {"zh": "💡 洞察", "en": "💡 Insights"},
    "risk_score": {"zh": "⚠️ 风险评分", "en": "⚠️ Risk Score"},
    "trade_signals": {"zh": "📊 交易信号", "en": "📊 Trading Signals"},
    "data_title": {"zh": "📋 数据表格", "en": "📋 Data Tables"},
    "show_cols": {"zh": "显示列", "en": "Columns"},
    "download_csv": {"zh": "📥 下载CSV", "en": "📥 Download CSV"},
    "ai_title": {"zh": "🤖 AI分析", "en": "🤖 AI Analysis"},
    "ai_mode": {"zh": "AI 模式", "en": "AI Mode"},
    "ai_trend": {"zh": "📈 趋势", "en": "📈 Trend"},
    "ai_prediction": {"zh": "🔮 预测解读", "en": "🔮 Prediction"},
    "ai_comprehensive": {"zh": "📊 综合", "en": "📊 Comprehensive"},
    "ai_custom": {"zh": "✏️ 自定义", "en": "✏️ Custom"},
    "ai_question": {"zh": "问题", "en": "Question"},
    "ai_placeholder": {"zh": "输入问题...", "en": "Enter your question..."},
    "btn_ai_analyze": {"zh": "🚀 AI分析", "en": "🚀 Analyze"},
    "ai_thinking": {"zh": "AI思考中...", "en": "AI thinking..."},
    "ai_result": {"zh": "🤖 分析结果", "en": "🤖 Analysis Result"},
    "stats_title": {"zh": "📊 统计报告", "en": "📊 Statistical Report"},
    "desc_stats": {"zh": "描述统计", "en": "Descriptive Stats"},
    "corr_matrix": {"zh": "相关矩阵", "en": "Correlation Matrix"},
    "health_title": {"zh": "🏥 数据健康检查", "en": "🏥 Data Health Check"},
    "health_score": {"zh": "健康评分", "en": "Health Score"},
    "completeness": {"zh": "完整性", "en": "Completeness"},
    "consistency": {"zh": "一致性", "en": "Consistency"},
    "timeliness": {"zh": "时效性", "en": "Timeliness"},
    "outliers": {"zh": "异常值检测", "en": "Outlier Detection"},
    "missing_values": {"zh": "缺失值分布", "en": "Missing Values"},
    "compare_title": {"zh": "🔄 多领域对比分析", "en": "🔄 Multi-field Comparison"},
    "export_title": {"zh": "📥 导出分析报告", "en": "📥 Export Report"},
    "btn_export_html": {"zh": "📄 导出HTML报告", "en": "📄 Export HTML"},
    "btn_export_csv": {"zh": "📊 导出完整CSV", "en": "📊 Export Full CSV"},
    "welcome_input": {"zh": "📁 数据输入", "en": "📁 Data Input"},
    "welcome_core": {"zh": "📈 核心指标", "en": "📈 Core Indices"},
    "welcome_pred": {"zh": "🔮 预测功能", "en": "🔮 Prediction"},
    "welcome_new": {"zh": "🆕 v5 新特性", "en": "🆕 v5 New Features"},
    "sidebar_start": {"zh": "👈 请在左侧上传数据开始分析", "en": "👈 Upload data in the sidebar to start"},
    "err_no_data": {"zh": "请先上传数据", "en": "Please upload data first"},
    "err_chart_fail": {"zh": "图表生成失败: {}", "en": "Chart failed: {}"},
    "adv_ensemble": {"zh": "🔮 综合集成 (推荐)", "en": "🔮 Ensemble (Rec.)"},
    "adv_lifecycle": {"zh": "📈 生命周期", "en": "📈 Lifecycle"},
    "adv_divergence": {"zh": "⚡ 背离检测", "en": "⚡ Divergence"},
    "adv_breakout": {"zh": "🎯 突破预测", "en": "🎯 Breakout"},
    "adv_monte_carlo": {"zh": "🎲 蒙特卡洛", "en": "🎲 Monte Carlo"},
    "adv_grey": {"zh": "📊 灰色预测", "en": "📊 Grey GM(1,1)"},
    "adv_markov": {"zh": "🔄 马尔可夫", "en": "🔄 Markov Chain"},
    "adv_multifactor": {"zh": "📉 多因子", "en": "📉 Multi-factor"},
    "ollama_url": {"zh": "Ollama地址", "en": "Ollama URL"},
    "pull_model": {"zh": "📥 拉取模型", "en": "📥 Pull Model"},
    "install_instructions": {"zh": "安装说明", "en": "Install Guide"},
    "temperature": {"zh": "Temperature", "en": "Temperature"},
}


class I18n:
    """国际化管理器 / Internationalization Manager"""
    def __init__(self, lang: str = "zh"):
        self.lang = lang

    def t(self, key: str, *args) -> str:
        entry = TRANSLATIONS.get(key, {})
        text = entry.get(self.lang, entry.get("zh", key))
        if args:
            try:
                text = text.format(*args)
            except (IndexError, KeyError):
                pass
        return text

    def switch(self, lang: str):
        self.lang = lang

    @property
    def is_zh(self) -> bool:
        return self.lang == "zh"


_i18n = I18n("zh")

def get_i18n() -> I18n:
    return _i18n

def set_language(lang: str):
    _i18n.switch(lang)

def t(key: str, *args) -> str:
    return _i18n.t(key, *args)
