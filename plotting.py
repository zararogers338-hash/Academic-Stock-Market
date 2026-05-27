# plotting.py
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

def _auto_time_mode(df: pd.DataFrame, force_mode: str) -> str:
    if force_mode in ("calendar", "paper"): return force_mode
    try:
        y_min = int(df["date"].dt.year.min())
        y_max = int(df["date"].dt.year.max())
    except:
        return "calendar"
    cur_y = pd.Timestamp.now().year + 1
    if y_min >= 1900 and y_max > cur_y + 5:
        return "paper"
    return "calendar"

def _prepare_x(df: pd.DataFrame, time_mode: str):
    if time_mode == "paper":
        return pd.Series(np.arange(len(df))), "Paper Sequence Time t"
    return df["date"], "Calendar Time"

def plot_dashboard(datasets: dict, show_subindices: bool, time_mode: str, smooth_window: int, tech_indicators: list):
    mode = _auto_time_mode(next(iter(datasets.values())), time_mode) if datasets else "calendar"

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.55, 0.20, 0.15, 0.10],
        subplot_titles=("Academic Stock Index", "Derived Indicators", "Paper Count & Cumulative", "Technical Indicators"),
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]]
    )

    colors = ["#00ffaa", "#ff5555", "#55ff77", "#ffdd55", "#aa00ff", "#00aaff"]
    for i, (name, df) in enumerate(datasets.items()):
        color = colors[i % len(colors)]
        x, x_title = _prepare_x(df, mode)

        sw = smooth_window
        plot_total = df["total"].rolling(sw, min_periods=1, center=True).mean() if sw > 1 else df["total"]
        plot_nq = df["NQ"].rolling(sw, min_periods=1, center=True).mean() if sw > 1 else df["NQ"]
        plot_dj = df["DJ"].rolling(sw, min_periods=1, center=True).mean() if sw > 1 else df["DJ"]
        plot_cph = df["CPH"].rolling(sw, min_periods=1, center=True).mean() if sw > 1 else df["CPH"]

        fig.add_trace(
            go.Candlestick(x=x, open=df["open"], high=df["high"], low=df["low"], close=plot_total,
                           name=f"{name} Index", increasing_line_color=color, decreasing_line_color="#ff4444"),
            row=1, col=1
        )

        if show_subindices:
            fig.add_trace(go.Scatter(x=x, y=plot_nq, name=f"{name} NQ", line=dict(color="#ff5555", width=2.8)), row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=plot_dj, name=f"{name} DJ", line=dict(color="#ffdd55", width=2.5)), row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=plot_cph, name=f"{name} CPH", line=dict(color="#55ff77", width=2.5)), row=1, col=1)

        fig.add_trace(go.Scatter(x=x, y=df["AVI"], name=f"{name} AVI", line=dict(color="#9aa0ff")), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["AMI"], name=f"{name} AMI", line=dict(color="#ff9ad5")), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["AFGI"], name=f"{name} AFGI", line=dict(color="#66d9ef")), row=2, col=1)

        if not df["p"].empty and df["p"].sum() > 0:
            fig.add_trace(go.Bar(x=x, y=df["p"], name=f"{name} Papers", opacity=0.55), row=3, col=1)
            cum_p = df["p"].cumsum()
            fig.add_trace(go.Scatter(x=x, y=cum_p, name=f"{name} Cumulative", line=dict(color="#bbbbff", dash="dot"), yaxis="y4"), row=3, col=1, secondary_y=True)

        # Technical indicators
        if "SMA20" in tech_indicators and "SMA20" in df.columns:
            fig.add_trace(go.Scatter(x=x, y=df["SMA20"], name=f"{name} SMA20", line=dict(color="#ffff55", dash="dash")), row=1, col=1)
        if "EMA12" in tech_indicators and "EMA12" in df.columns:
            fig.add_trace(go.Scatter(x=x, y=df["EMA12"], name=f"{name} EMA12", line=dict(color="#ffaa00")), row=1, col=1)
        if "BB" in tech_indicators and "BB_upper" in df.columns:
            fig.add_trace(go.Scatter(x=x, y=df["BB_upper"], name=f"{name} BB Upper", line=dict(color="#8888ff", dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=df["BB_lower"], name=f"{name} BB Lower", line=dict(color="#8888ff", dash="dot")), row=1, col=1)
        if "MACD" in tech_indicators and "MACD" in df.columns:
            fig.add_trace(go.Scatter(x=x, y=df["MACD"], name=f"{name} MACD", line=dict(color="#00aaff")), row=4, col=1)
            fig.add_trace(go.Scatter(x=x, y=df["MACD_signal"], name=f"{name} Signal", line=dict(color="#ffaa00")), row=4, col=1)
        if "RSI" in tech_indicators and "RSI" in df.columns:
            fig.add_trace(go.Scatter(x=x, y=df["RSI"], name=f"{name} RSI", line=dict(color="#ff66aa")), row=4, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=4, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=4, col=1)

    fig.update_xaxes(title_text=x_title, row=4, col=1)
    fig.update_yaxes(title_text="Papers per Period", row=3, col=1)
    fig.update_yaxes(title_text="Cumulative Papers", secondary_y=True, row=3, col=1)

    fig.update_layout(
        title="Academic Stock Market Dynamic Evaluation System v4",
        template="plotly_dark", height=1100, hovermode="x unified",
        legend=dict(orientation="h", y=1.02, x=0),
        margin=dict(l=30, r=30, t=60, b=30)
    )
    return fig


def plot_prediction_chart(df: pd.DataFrame, predictions: dict, target: str = "total"):
    """绘制带预测的图表"""
    fig = go.Figure()
    
    # 历史数据
    fig.add_trace(go.Scatter(
        x=df["date"],
        y=df[target],
        mode="lines",
        name=f"{target} 历史数据",
        line=dict(color="#00ffaa", width=2)
    ))
    
    # 预测数据
    if target in predictions:
        pred = predictions[target]
        
        # 预测线
        fig.add_trace(go.Scatter(
            x=pred.dates,
            y=pred.values,
            mode="lines+markers",
            name=f"{target} 预测",
            line=dict(color="#ffaa00", width=2, dash="dash")
        ))
        
        # 置信区间
        fig.add_trace(go.Scatter(
            x=list(pred.dates) + list(pred.dates[::-1]),
            y=list(pred.upper_bound) + list(pred.lower_bound[::-1]),
            fill="toself",
            fillcolor="rgba(255,170,0,0.2)",
            line=dict(color="rgba(255,170,0,0)"),
            name="95% 置信区间"
        ))
    
    fig.update_layout(
        title=f"{target} 指数预测",
        template="plotly_dark",
        height=500,
        xaxis_title="时间",
        yaxis_title="指数值",
        hovermode="x unified"
    )
    
    return fig
