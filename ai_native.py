# ai_native.py
# 原生AI分析模块 - Native AI Analysis Module
# 为每个功能标签页提供全面的AI分析能力
# Provides comprehensive AI analysis capabilities for every tab

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime

from i18n import get_i18n


def _safe_val(df, col, idx=-1, default=0.0):
    """安全取值"""
    if col in df.columns and len(df) > abs(idx):
        try:
            return float(df[col].iloc[idx])
        except:
            pass
    return default


def _basic_stats(series: pd.Series) -> dict:
    """基础统计"""
    s = pd.to_numeric(series, errors='coerce').dropna()
    if len(s) == 0:
        return {"mean": 0, "std": 0, "min": 0, "max": 0, "latest": 0, "trend": "N/A"}
    diff = s.diff().dropna()
    recent_trend = "上升" if diff.tail(3).mean() > 0 else "下降" if diff.tail(3).mean() < 0 else "平稳"
    return {
        "mean": float(s.mean()), "std": float(s.std()), "min": float(s.min()),
        "max": float(s.max()), "latest": float(s.iloc[-1]),
        "trend": recent_trend, "count": len(s),
        "pct_change_5": float(s.pct_change(5).iloc[-1] * 100) if len(s) > 5 else 0,
    }


def _compute_signals(df: pd.DataFrame) -> dict:
    """计算综合买卖信号"""
    signals = {}

    if "total" not in df.columns or len(df) < 5:
        return {"overall": "HOLD", "confidence": 0.5, "signals": {}}

    total = df["total"]
    current = float(total.iloc[-1])

    # RSI
    delta = total.diff()
    gain = delta.where(delta > 0, 0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=1).mean()
    rs = gain / (loss + 1e-6)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])
    if rsi > 70:
        signals["RSI"] = {"signal": "SELL", "value": rsi, "desc": "超买区"}
    elif rsi < 30:
        signals["RSI"] = {"signal": "BUY", "value": rsi, "desc": "超卖区"}
    else:
        signals["RSI"] = {"signal": "HOLD", "value": rsi, "desc": "中性区"}

    # MA Cross
    ma5 = float(total.rolling(5, min_periods=1).mean().iloc[-1])
    ma20 = float(total.rolling(20, min_periods=1).mean().iloc[-1])
    if current > ma5 > ma20:
        signals["MA"] = {"signal": "BUY", "value": f"MA5={ma5:.1f}>MA20={ma20:.1f}", "desc": "多头排列"}
    elif current < ma5 < ma20:
        signals["MA"] = {"signal": "SELL", "value": f"MA5={ma5:.1f}<MA20={ma20:.1f}", "desc": "空头排列"}
    else:
        signals["MA"] = {"signal": "HOLD", "value": f"MA5={ma5:.1f},MA20={ma20:.1f}", "desc": "交叉震荡"}

    # MACD
    ema12 = total.ewm(span=12, min_periods=1).mean()
    ema26 = total.ewm(span=26, min_periods=1).mean()
    macd = ema12 - ema26
    signal_line = macd.ewm(span=9, min_periods=1).mean()
    macd_hist = float((macd - signal_line).iloc[-1])
    if macd_hist > 0 and float(macd.diff().iloc[-1]) > 0:
        signals["MACD"] = {"signal": "BUY", "value": macd_hist, "desc": "金叉向上"}
    elif macd_hist < 0 and float(macd.diff().iloc[-1]) < 0:
        signals["MACD"] = {"signal": "SELL", "value": macd_hist, "desc": "死叉向下"}
    else:
        signals["MACD"] = {"signal": "HOLD", "value": macd_hist, "desc": "信号不明确"}

    # Bollinger Bands
    bb_ma = float(total.rolling(20, min_periods=1).mean().iloc[-1])
    bb_std = float(total.rolling(20, min_periods=1).std().iloc[-1])
    bb_upper = bb_ma + 2 * bb_std
    bb_lower = bb_ma - 2 * bb_std
    if current > bb_upper:
        signals["BB"] = {"signal": "SELL", "value": f"{current:.1f}>{bb_upper:.1f}", "desc": "突破上轨"}
    elif current < bb_lower:
        signals["BB"] = {"signal": "BUY", "value": f"{current:.1f}<{bb_lower:.1f}", "desc": "跌破下轨"}
    else:
        signals["BB"] = {"signal": "HOLD", "value": f"{bb_lower:.1f}<{current:.1f}<{bb_upper:.1f}", "desc": "通道内运行"}

    # CPH divergence
    if "CPH" in df.columns and "NQ" in df.columns:
        cph = float(df["CPH"].iloc[-1])
        nq = float(df["NQ"].iloc[-1])
        div = cph - nq
        if div > 20:
            signals["Divergence"] = {"signal": "SELL", "value": div, "desc": "过热背离(CPH>>NQ)"}
        elif div < -20:
            signals["Divergence"] = {"signal": "BUY", "value": div, "desc": "低估背离(NQ>>CPH)"}
        else:
            signals["Divergence"] = {"signal": "HOLD", "value": div, "desc": "背离正常"}

    # Momentum
    if len(total) > 5:
        mom = float(total.pct_change(5).iloc[-1])
        if mom > 0.1:
            signals["Momentum"] = {"signal": "BUY", "value": f"{mom*100:.1f}%", "desc": "强势上涨动量"}
        elif mom < -0.1:
            signals["Momentum"] = {"signal": "SELL", "value": f"{mom*100:.1f}%", "desc": "强势下跌动量"}
        else:
            signals["Momentum"] = {"signal": "HOLD", "value": f"{mom*100:.1f}%", "desc": "动量平稳"}

    # Overall
    buy_count = sum(1 for s in signals.values() if s["signal"] == "BUY")
    sell_count = sum(1 for s in signals.values() if s["signal"] == "SELL")
    total_count = len(signals)

    if buy_count > sell_count + 1:
        overall = "STRONG_BUY"
        confidence = buy_count / total_count
    elif buy_count > sell_count:
        overall = "BUY"
        confidence = buy_count / total_count
    elif sell_count > buy_count + 1:
        overall = "STRONG_SELL"
        confidence = sell_count / total_count
    elif sell_count > buy_count:
        overall = "SELL"
        confidence = sell_count / total_count
    else:
        overall = "HOLD"
        confidence = 0.5

    return {"overall": overall, "confidence": confidence, "signals": signals}


# ==================== AI Prompt Builders for Each Tab ====================

def build_kline_ai_prompt(df: pd.DataFrame, signals: dict, lang: str = "zh") -> str:
    """构建K线AI分析提示词"""
    stats = {col: _basic_stats(df[col]) for col in ["total", "NQ", "DJ", "CPH", "AVI", "AMI"] if col in df.columns}
    sig_summary = "\n".join([f"  {k}: {v['signal']} ({v['desc']})" for k, v in signals.get("signals", {}).items()])

    if lang == "zh":
        return f"""你是学术计量学股市分析专家。请对以下K线数据进行深度技术分析。

## 数据概览
- 数据量: {len(df)} 条记录
- 时间范围: {df['date'].min()} ~ {df['date'].max()}

## 各指标当前统计
{chr(10).join([f"- {k}: 最新={v['latest']:.2f}, 均值={v['mean']:.2f}, 标准差={v['std']:.2f}, 近期趋势={v['trend']}, 5期变化={v['pct_change_5']:.1f}%" for k,v in stats.items()])}

## 技术信号汇总
- 综合信号: {signals.get('overall', 'N/A')} (置信度: {signals.get('confidence', 0):.0%})
{sig_summary}

## 最近5条数据
{df.tail(5).to_string()}

请提供:
1. 📈 K线形态分析（当前处于什么形态，是否有经典K线组合）
2. 📊 技术指标综合解读（RSI/MACD/均线/布林带的联合研判）
3. 🎯 关键支撑位与阻力位
4. 🔮 短期走势预判（3-5期）
5. ⚡ 买入/卖出建议与仓位建议
6. ⚠️ 风险提示

请用结构化方式输出，每个部分用表情符号标记。"""
    else:
        return f"""You are an academic bibliometrics stock market analyst. Analyze the following K-line data.

## Data: {len(df)} records from {df['date'].min()} to {df['date'].max()}

## Index Stats:
{chr(10).join([f"- {k}: Latest={v['latest']:.2f}, Mean={v['mean']:.2f}, Std={v['std']:.2f}, Trend={v['trend']}, 5p_chg={v['pct_change_5']:.1f}%" for k,v in stats.items()])}

## Signals: Overall={signals.get('overall', 'N/A')} (Conf: {signals.get('confidence', 0):.0%})
{sig_summary}

Provide: 1) K-line pattern analysis 2) Technical indicators interpretation 3) Support/resistance levels 4) Short-term forecast 5) Buy/sell recommendations 6) Risk warnings"""


def build_prediction_ai_prompt(df: pd.DataFrame, predictions: dict, adv_predictions: dict, lang: str = "zh") -> str:
    """构建预测AI解读提示词"""
    pred_summary = ""
    if predictions:
        for tgt, pred in predictions.items():
            pred_summary += f"\n  {tgt}: 最新历史值={_safe_val(df, tgt):.2f}, 预测值=[{', '.join([f'{v:.2f}' for v in pred.values[:5]])}], 置信度={pred.confidence*100:.0f}%"

    adv_summary = ""
    if adv_predictions:
        for method, pred in adv_predictions.items():
            adv_summary += f"\n  {method}: 风险评分={pred.risk_score:.0f}/100, 预测值=[{', '.join([f'{v:.2f}' for v in pred.values[:5]])}]"
            adv_summary += f"\n    洞察: {'; '.join(pred.insights[:3])}"

    signals = _compute_signals(df)

    if lang == "zh":
        return f"""你是学术趋势预测专家。请对以下预测结果进行深度解读。

## 基础预测结果{pred_summary}

## 高级预测结果{adv_summary}

## 当前交易信号: {signals['overall']} (置信度: {signals['confidence']:.0%})

## 历史数据概要
- 数据量: {len(df)} 条
- 综合指数范围: {_safe_val(df, 'total', 0):.2f} ~ {df['total'].max() if 'total' in df.columns else 'N/A'}

请提供:
1. 🔮 预测结果综合解读（各方法一致性分析）
2. 📈 趋势研判（短中长期）
3. 🎯 关键转折点预警
4. 💰 买入/卖出时机建议（附具体阈值）
5. ⚠️ 预测风险评估（各方法偏差分析）
6. 📋 具体操作建议（分场景给出策略）

请直接给出具有操作性的建议，不要过于保守。"""
    else:
        return f"""You are a prediction expert. Interpret these results:

## Basic Predictions{pred_summary}
## Advanced Predictions{adv_summary}
## Signal: {signals['overall']} (Conf: {signals['confidence']:.0%})

Provide: 1) Prediction interpretation 2) Trend assessment 3) Key turning points 4) Buy/sell timing 5) Risk assessment 6) Actionable recommendations"""


def build_stats_ai_prompt(df: pd.DataFrame, lang: str = "zh") -> str:
    """构建统计报告AI分析提示词"""
    cols = [c for c in ["total", "NQ", "DJ", "CPH", "AVI", "AMI", "p", "c"] if c in df.columns]
    desc_stats = df[cols].describe().to_string() if cols else "无数据"

    corr_cols = [c for c in ["NQ", "DJ", "CPH", "AVI", "AMI"] if c in df.columns]
    corr = df[corr_cols].corr().to_string() if len(corr_cols) >= 2 else "N/A"

    # 分布检验
    skewness = {c: float(df[c].skew()) for c in cols if c in df.columns and df[c].dtype in ['float64', 'int64']}
    kurtosis = {c: float(df[c].kurtosis()) for c in cols if c in df.columns and df[c].dtype in ['float64', 'int64']}

    if lang == "zh":
        return f"""你是统计分析专家。请对以下学术股市数据提供全面的AI统计报告。

## 描述统计
{desc_stats}

## 相关矩阵
{corr}

## 偏度: {skewness}
## 峰度: {kurtosis}

## 最近数据
{df[cols].tail(5).to_string() if cols else 'N/A'}

请生成专业的AI统计报告，包括:
1. 📊 数据分布特征分析（偏度、峰度、正态性评估）
2. 🔗 指标间相关性深度解读（哪些指标强相关/弱相关）
3. 📈 趋势统计分析（各指标的增长率、加速度）
4. ⚠️ 异常值和离群点检测
5. 🎯 关键统计发现（3-5条最重要的统计发现）
6. 📋 数据质量评分（以表格形式给出各维度评分）
7. 💡 统计学建议（基于数据特征的后续分析建议）

请以专业统计报告格式输出。"""
    else:
        return f"""Generate a comprehensive statistical AI report for this academic stock data:

## Descriptive Stats
{desc_stats}

## Correlation
{corr}

## Skewness: {skewness}
## Kurtosis: {kurtosis}

Include: 1) Distribution analysis 2) Correlation interpretation 3) Trend stats 4) Outlier detection 5) Key findings 6) Quality scores 7) Recommendations"""


def build_health_ai_prompt(df: pd.DataFrame, health_scores: dict, lang: str = "zh") -> str:
    """构建数据健康AI检查提示词"""
    cols = [c for c in ["total", "NQ", "DJ", "CPH", "AVI", "AMI", "p", "c", "r", "e", "g"] if c in df.columns]

    missing = {c: int(df[c].isna().sum()) for c in cols}
    missing_pct = {c: f"{df[c].isna().mean()*100:.1f}%" for c in cols}

    # 数据间隔
    gap_info = "N/A"
    if "date" in df.columns and len(df) > 1:
        gaps = df["date"].diff().dropna()
        gap_info = f"中位间隔={gaps.median().days}天, 最大间隔={gaps.max().days}天, 最小间隔={gaps.min().days}天"

    # 异常值检测(IQR)
    outliers = {}
    for c in cols:
        if c in df.columns and df[c].dtype in ['float64', 'int64']:
            q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
            iqr = q3 - q1
            n_outliers = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
            outliers[c] = n_outliers

    if lang == "zh":
        return f"""你是数据质量专家。请对以下学术股市数据进行全面的AI健康诊断。

## 健康评分
- 总体评分: {health_scores.get('overall', 'N/A'):.0f}/100
- 完整性: {health_scores.get('completeness', 'N/A'):.0f}/100
- 一致性: {health_scores.get('consistency', 'N/A'):.0f}/100
- 时效性: {health_scores.get('timeliness', 'N/A'):.0f}/100

## 数据概要
- 总记录数: {len(df)}
- 列数: {len(cols)}
- 时间跨度: {df['date'].min() if 'date' in df.columns else 'N/A'} ~ {df['date'].max() if 'date' in df.columns else 'N/A'}
- 时间间隔: {gap_info}

## 缺失值: {missing}
## 缺失率: {missing_pct}
## 异常值(IQR法): {outliers}

请生成AI数据健康报告:
1. 🏥 健康诊断总评（用"体检报告"风格）
2. 🔍 各维度详细诊断（完整性/一致性/时效性/准确性）
3. ⚠️ 数据质量风险点（红色预警项）
4. 🛠️ 数据修复建议（具体可操作的修复方案）
5. 📊 各指标健康评分表（表格形式，每个指标打分）
6. 💡 数据采集改进建议
7. 🎯 综合建议（影响分析可靠性的关键因素）

请输出详尽的诊断报告。"""
    else:
        return f"""AI data health diagnosis for academic stock data:

## Scores: Overall={health_scores.get('overall', 'N/A'):.0f}/100, Completeness={health_scores.get('completeness', 'N/A'):.0f}, Consistency={health_scores.get('consistency', 'N/A'):.0f}, Timeliness={health_scores.get('timeliness', 'N/A'):.0f}
## Records: {len(df)}, Missing: {missing_pct}, Outliers: {outliers}, Gaps: {gap_info}

Generate health report: 1) Overall diagnosis 2) Dimension details 3) Risk points 4) Fix suggestions 5) Index scores 6) Collection improvements 7) Key recommendations"""


def build_compare_ai_prompt(datasets: Dict[str, pd.DataFrame], lang: str = "zh") -> str:
    """构建对比分析AI提示词"""
    comparison = {}
    for name, df in datasets.items():
        comparison[name] = {}
        for col in ["total", "NQ", "DJ", "CPH", "AVI", "AMI"]:
            if col in df.columns:
                comparison[name][col] = _basic_stats(df[col])

    if lang == "zh":
        summary = ""
        for name, stats in comparison.items():
            summary += f"\n### {name}\n"
            for col, s in stats.items():
                summary += f"  {col}: 最新={s['latest']:.2f}, 均值={s['mean']:.2f}, 趋势={s['trend']}, 波动={s['std']:.2f}\n"

        return f"""你是学术计量学对比分析专家。请对以下多个研究领域进行全面AI对比分析。

## 各领域数据概要{summary}

请生成AI对比分析报告:
1. 🏆 综合排名（哪个领域表现最好/最差）
2. 📊 各维度对比（创新活力NQ/稳健性DJ/泡沫风险CPH）
3. 📈 趋势对比（各领域增长态势差异）
4. ⚡ 差异化特征（每个领域独特的优劣势）
5. 🔮 发展潜力排名（未来最有前景的领域）
6. ⚠️ 风险对比（各领域面临的不同风险）
7. 💡 投资建议（如果要"投资"学术研究，应该选哪个领域）

请给出有对比性的、有观点的分析。"""
    else:
        summary = ""
        for name, stats in comparison.items():
            summary += f"\n### {name}\n"
            for col, s in stats.items():
                summary += f"  {col}: Latest={s['latest']:.2f}, Mean={s['mean']:.2f}, Trend={s['trend']}\n"
        return f"""Compare these research fields: {summary}
Include: 1) Rankings 2) Dimension comparison 3) Trend comparison 4) Unique features 5) Potential ranking 6) Risk comparison 7) Investment advice"""


def build_data_ai_prompt(df: pd.DataFrame, lang: str = "zh") -> str:
    """构建数据表格AI分析提示词"""
    cols = [c for c in df.columns if c not in ["date", "time_idx", "year", "month"]]
    sample = df[cols[:10]].tail(10).to_string() if cols else "N/A"
    desc = df[cols[:10]].describe().to_string() if cols else "N/A"

    if lang == "zh":
        return f"""你是数据分析专家。请对以下学术股市数据表格进行AI智能分析。

## 数据列: {', '.join(cols[:15])}
## 数据量: {len(df)} 条

## 最近10条数据
{sample}

## 描述统计
{desc}

请提供:
1. 📋 数据结构分析（各列含义、数据类型、取值范围）
2. 🔍 数据模式识别（是否存在周期性、趋势性、季节性）
3. 📊 关键指标摘要（最重要的3-5个发现）
4. ⚠️ 数据异常标注（哪些数据点可能有问题）
5. 💡 数据使用建议（适合做什么类型的分析）

请以数据分析师的视角输出。"""
    else:
        return f"""Analyze this data table:
Columns: {', '.join(cols[:15])}, Records: {len(df)}
Sample:\n{sample}
Stats:\n{desc}
Provide: 1) Structure analysis 2) Pattern recognition 3) Key findings 4) Anomaly flags 5) Usage recommendations"""


def build_buysell_ai_prompt(df: pd.DataFrame, signals: dict, predictions: dict, lang: str = "zh") -> str:
    """构建买进卖出AI建议提示词"""
    sig = signals
    pred_text = ""
    if predictions:
        for tgt, pred in predictions.items():
            direction = "上涨" if pred.values[-1] > pred.values[0] else "下跌"
            pred_text += f"\n  {tgt}: 预测{direction}, 终值={pred.values[-1]:.2f}, 置信度={pred.confidence*100:.0f}%"

    # compute additional metrics
    total = df["total"] if "total" in df.columns else pd.Series([50])
    current = float(total.iloc[-1])
    ma5 = float(total.rolling(5, min_periods=1).mean().iloc[-1])
    ma10 = float(total.rolling(10, min_periods=1).mean().iloc[-1])
    ma20 = float(total.rolling(20, min_periods=1).mean().iloc[-1])
    vol = float(total.rolling(10, min_periods=1).std().iloc[-1])
    recent_high = float(total.tail(20).max())
    recent_low = float(total.tail(20).min())

    if lang == "zh":
        return f"""你是学术投资策略专家。请基于以下全面数据给出明确的买进/卖出建议。

## 综合信号: {sig.get('overall', 'N/A')} (置信度: {sig.get('confidence', 0):.0%})
## 各项技术信号:
{chr(10).join([f"  {k}: {v['signal']} - {v['desc']} (值: {v['value']})" for k, v in sig.get('signals', {}).items()])}

## 预测趋势{pred_text if pred_text else chr(10)+'  暂无预测数据'}

## 关键数值
- 当前值: {current:.2f}
- MA5/MA10/MA20: {ma5:.2f} / {ma10:.2f} / {ma20:.2f}
- 波动率: {vol:.2f}
- 近20期最高: {recent_high:.2f}
- 近20期最低: {recent_low:.2f}
- 距高点: {(current/recent_high-1)*100:.1f}%
- 距低点: {(current/recent_low-1)*100:.1f}%

请给出明确的、可操作的买卖建议:
1. 🎯 **明确判断**: 现在应该【买入/卖出/持有观望】？（直接表态）
2. 💰 **仓位建议**: 建议投入多少比例的资源？
3. 📈 **买入策略**: 如果买入，最佳买入价位在哪里？分几次建仓？
4. 📉 **卖出策略**: 如果卖出，止损位和止盈位分别在哪里？
5. ⏰ **时机建议**: 最佳操作时间窗口是什么时候？
6. 🔄 **动态策略**: 如果市场走势与预期不符，应如何调整？
7. ⚠️ **风险评估**: 当前最大的风险是什么？最坏情况会怎样？

⚡请直接给出有观点的建议，不要模棱两可。"""
    else:
        return f"""Give clear buy/sell advice based on:
Signal: {sig.get('overall', 'N/A')} ({sig.get('confidence', 0):.0%})
Signals: {chr(10).join([f"  {k}: {v['signal']} - {v['desc']}" for k, v in sig.get('signals', {}).items()])}
Predictions: {pred_text}
Current: {current:.2f}, MA5/10/20: {ma5:.2f}/{ma10:.2f}/{ma20:.2f}, Vol: {vol:.2f}

Give: 1) Clear recommendation 2) Position size 3) Buy strategy 4) Sell strategy 5) Timing 6) Adjustment plan 7) Risk assessment"""


# ==================== AI Signal Overlay Data ====================

def compute_ai_kline_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算K线图上的AI买卖信号标注点
    Returns DataFrame with columns: date, signal_type, price, reason
    """
    if "total" not in df.columns or len(df) < 20:
        return pd.DataFrame(columns=["date", "signal_type", "price", "reason"])

    signals_list = []
    total = df["total"].values
    dates = df["date"].values

    # RSI signals
    delta = pd.Series(total).diff()
    gain = delta.where(delta > 0, 0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=1).mean()
    rsi = 100 - (100 / (1 + gain / (loss + 1e-6)))

    # MA
    ma5 = pd.Series(total).rolling(5, min_periods=1).mean()
    ma20 = pd.Series(total).rolling(20, min_periods=1).mean()

    # MACD
    ema12 = pd.Series(total).ewm(span=12, min_periods=1).mean()
    ema26 = pd.Series(total).ewm(span=26, min_periods=1).mean()
    macd = ema12 - ema26
    signal_line = macd.ewm(span=9, min_periods=1).mean()

    for i in range(20, len(df)):
        buy_score = 0
        sell_score = 0
        reasons_buy = []
        reasons_sell = []

        # RSI
        if rsi.iloc[i] < 30:
            buy_score += 2
            reasons_buy.append("RSI超卖")
        elif rsi.iloc[i] > 70:
            sell_score += 2
            reasons_sell.append("RSI超买")

        # Golden/Death cross
        if ma5.iloc[i] > ma20.iloc[i] and ma5.iloc[i-1] <= ma20.iloc[i-1]:
            buy_score += 3
            reasons_buy.append("金叉")
        elif ma5.iloc[i] < ma20.iloc[i] and ma5.iloc[i-1] >= ma20.iloc[i-1]:
            sell_score += 3
            reasons_sell.append("死叉")

        # MACD cross
        if macd.iloc[i] > signal_line.iloc[i] and macd.iloc[i-1] <= signal_line.iloc[i-1]:
            buy_score += 2
            reasons_buy.append("MACD金叉")
        elif macd.iloc[i] < signal_line.iloc[i] and macd.iloc[i-1] >= signal_line.iloc[i-1]:
            sell_score += 2
            reasons_sell.append("MACD死叉")

        # CPH divergence
        if "CPH" in df.columns and "NQ" in df.columns:
            div = df["CPH"].iloc[i] - df["NQ"].iloc[i]
            if div > 25:
                sell_score += 1
                reasons_sell.append("过热")
            elif div < -25:
                buy_score += 1
                reasons_buy.append("低估")

        if buy_score >= 3:
            signals_list.append({
                "date": dates[i], "signal_type": "BUY",
                "price": total[i], "reason": "+".join(reasons_buy),
                "score": buy_score
            })
        elif sell_score >= 3:
            signals_list.append({
                "date": dates[i], "signal_type": "SELL",
                "price": total[i], "reason": "+".join(reasons_sell),
                "score": sell_score
            })

    return pd.DataFrame(signals_list) if signals_list else pd.DataFrame(columns=["date", "signal_type", "price", "reason", "score"])


def compute_health_scores(df: pd.DataFrame) -> dict:
    """计算数据健康评分"""
    ac = [c for c in ["total", "NQ", "DJ", "CPH", "AVI", "AMI", "p", "c", "r", "e", "g"] if c in df.columns]
    completeness = df[ac].notna().mean().mean() * 100 if ac else 0
    consistency = 100
    if "total" in df.columns and len(df) > 2:
        pct = df["total"].pct_change().dropna().abs()
        consistency = max(0, 100 - (pct > 0.5).sum() * 10)
    timeliness = 100
    if "date" in df.columns and len(df) > 1:
        gaps = df["date"].diff().dropna()
        if len(gaps) > 0:
            mg = gaps.median().days
            xg = gaps.max().days
            if mg > 0 and xg > mg * 5:
                timeliness = max(0, 100 - (xg / mg - 1) * 20)
    overall = completeness * 0.4 + consistency * 0.3 + timeliness * 0.3
    return {"overall": overall, "completeness": completeness, "consistency": consistency, "timeliness": timeliness}
