# advanced_charts_v5.py - Enhanced Charts Module v5 / 增强图表模块v5
# New: drawdown, volatility cone, cumulative returns, rolling sharpe, health dashboard

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List

THEME_COLORS = {
    "neon": ["#00ffaa","#ff5555","#55ff77","#ffdd55","#aa00ff","#00aaff","#ff77aa","#77ffaa"],
}
DEFAULT_THEME = "neon"

def get_theme_colors(theme=DEFAULT_THEME):
    return THEME_COLORS.get(theme, THEME_COLORS[DEFAULT_THEME])

def _safe_series(df, col, default=50.0):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series([default]*len(df), index=df.index)


# ==================== Distribution ====================
def plot_distribution_histogram(df, columns=None, bins=30, theme=DEFAULT_THEME):
    if columns is None: columns = ["total","NQ","DJ","CPH"]
    columns = [c for c in columns if c in df.columns][:4]
    if not columns: columns = list(df.select_dtypes(include=[np.number]).columns[:4])
    colors = get_theme_colors(theme)
    n = len(columns)
    rows, cn = (2, 2) if n > 2 else (1, max(1, n))
    fig = make_subplots(rows=rows, cols=cn, subplot_titles=columns[:rows*cn], vertical_spacing=0.15)
    pos = [(r+1, c+1) for r in range(rows) for c in range(cn)]
    for i, col in enumerate(columns):
        if i >= len(pos): break
        r, c = pos[i]
        data = pd.to_numeric(df[col], errors="coerce").dropna()
        if data.empty: continue
        fig.add_trace(go.Histogram(x=data, nbinsx=bins, name=col, marker_color=colors[i%len(colors)], opacity=0.75), row=r, col=c)
        fig.add_vline(x=data.mean(), line_dash="dash", line_color="white", annotation_text=f"μ={data.mean():.2f}", row=r, col=c)
    fig.update_layout(title="📊 Distribution / 分布直方图", template="plotly_dark", height=550)
    return fig


def plot_box_violin(df, columns=None, plot_type="both", theme=DEFAULT_THEME):
    if columns is None: columns = ["total","NQ","DJ","CPH","AVI","AMI"]
    columns = [c for c in columns if c in df.columns]
    colors = get_theme_colors(theme)
    fig = go.Figure()
    for i, col in enumerate(columns):
        data = pd.to_numeric(df[col], errors="coerce").dropna()
        if data.empty: continue
        fig.add_trace(go.Violin(y=data, name=col, box_visible=(plot_type=="both"), meanline_visible=True,
                                fillcolor=colors[i%len(colors)], opacity=0.6, line_color="white"))
    fig.update_layout(title="📦 Box-Violin / 箱线图", template="plotly_dark", height=500)
    return fig


# ==================== Composition ====================
def plot_composition_pie(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    contribs = {
        "NQ (Innovation/创新)": float(_safe_series(df,"NQ").iloc[-1]) * 0.40,
        "DJ (Robustness/稳健)": float(_safe_series(df,"DJ").iloc[-1]) * 0.35,
        "100-CPH (Anti-bubble/非泡沫)": (100 - float(_safe_series(df,"CPH").iloc[-1])) * 0.25,
    }
    fig = go.Figure(go.Pie(labels=list(contribs.keys()), values=list(contribs.values()),
                           hole=0.4, marker_colors=colors[:3], textinfo='label+percent'))
    fig.update_layout(title="🥧 Composition / 构成", template="plotly_dark", height=450)
    return fig


def plot_nightingale_rose(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    dc = df.copy()
    dc['year'] = pd.to_datetime(dc['date'], errors='coerce').dt.year
    yearly = dc.groupby('year').agg({'p':'sum','total':'mean'}).reset_index().dropna()
    if yearly.empty:
        fig = go.Figure(); fig.add_annotation(text="No data", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    fig = go.Figure()
    fig.add_trace(go.Barpolar(r=yearly['p'], theta=yearly['year'].astype(str), name='Papers/论文', marker_color=colors[0], opacity=0.8))
    sc = yearly['p'].max() / max(yearly['total'].max(), 1)
    fig.add_trace(go.Barpolar(r=yearly['total']*sc, theta=yearly['year'].astype(str), name='Index(scaled)/指数', marker_color=colors[1], opacity=0.6))
    fig.update_layout(title="🌹 Rose / 玫瑰图", template="plotly_dark", height=550, polar=dict(radialaxis=dict(visible=True)))
    return fig


def plot_treemap(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    last = df.iloc[-1] if len(df) > 0 else pd.Series()
    labels = ["Academic/学术","Innovation/创新","Robust/稳健","Risk/风险","NQ","EM","DJ","LP","CPH","AVI"]
    parents = ["","Academic/学术","Academic/学术","Academic/学术","Innovation/创新","Innovation/创新","Robust/稳健","Robust/稳健","Risk/风险","Risk/风险"]
    values = [100, 40, 35, 25, float(last.get("NQ",50)), float(last.get("EM",0.5)*50) if "EM" in df.columns else 25,
              float(last.get("DJ",50)), float(last.get("LP",0.5)*50) if "LP" in df.columns else 25,
              float(last.get("CPH",50)), float(last.get("AVI",10)*2)]
    fig = go.Figure(go.Treemap(labels=labels, parents=parents, values=values,
                                marker_colors=["#1a1a2e"]+colors[:3]+colors[:6], textinfo="label+value"))
    fig.update_layout(title="🌳 Treemap / 树状图", template="plotly_dark", height=500)
    return fig


# ==================== Correlation ====================
def plot_correlation_heatmap(df, theme=DEFAULT_THEME):
    nc = [c for c in ["total","NQ","DJ","CPH","AVI","AMI","AFGI","p","c"] if c in df.columns]
    if len(nc) < 2: nc = list(df.select_dtypes(include=[np.number]).columns[:8])
    if len(nc) < 2:
        fig = go.Figure(); fig.add_annotation(text="Need 2+ columns", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    corr = df[nc].corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale='RdBu_r', zmid=0,
                                text=np.round(corr.values, 2), texttemplate='%{text}', textfont={"size":11}))
    fig.update_layout(title="🔥 Correlation / 相关性热力图", template="plotly_dark", height=550)
    return fig


def plot_scatter_matrix(df, columns=None, theme=DEFAULT_THEME):
    if columns is None: columns = ["total","NQ","DJ","CPH"]
    columns = [c for c in columns if c in df.columns][:5]
    if len(columns) < 2:
        fig = go.Figure(); fig.add_annotation(text="Need 2+ cols", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    fig = px.scatter_matrix(df, dimensions=columns, color_discrete_sequence=get_theme_colors(theme))
    fig.update_traces(diagonal_visible=False, marker=dict(size=4, opacity=0.5))
    fig.update_layout(title="📊 Scatter Matrix / 散点矩阵", template="plotly_dark", height=650)
    return fig


# ==================== Multi-dimensional ====================
def plot_radar_chart(df, periods=None, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    n = len(df)
    if periods is None: periods = [n-1, n//2, 0] if n > 2 else list(range(n))
    cats = ["NQ","DJ","100-CPH","Stability/稳定","Momentum/动量"]
    fig = go.Figure()
    for i, idx in enumerate(periods):
        if idx >= n: continue
        row = df.iloc[idx]
        dt = pd.to_datetime(row.get('date','')).strftime('%Y-%m') if pd.notna(row.get('date')) else f"T{idx}"
        vals = [float(row.get("NQ",50)), float(row.get("DJ",50)), 100-float(row.get("CPH",50)),
                max(0, 100-float(row.get("AVI",10))*2), float(row.get("AMI",50))]
        fig.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]], fill='toself',
                                       fillcolor=colors[i%len(colors)], opacity=0.3, line_color=colors[i%len(colors)], name=dt))
    fig.update_layout(title="🎯 Radar / 雷达图", template="plotly_dark", height=500, polar=dict(radialaxis=dict(visible=True, range=[0,100])))
    return fig


def plot_parallel_coordinates(df, theme=DEFAULT_THEME):
    dp = df.copy(); dp['time_idx'] = range(len(dp))
    dims = []
    for col in ["total","NQ","DJ","CPH","AVI","AMI"]:
        if col in dp.columns:
            s = pd.to_numeric(dp[col], errors="coerce").fillna(0)
            dims.append(dict(range=[s.min(), s.max()], label=col, values=s))
    if not dims:
        fig = go.Figure(); fig.add_annotation(text="No data", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    fig = go.Figure(go.Parcoords(line=dict(color=dp['time_idx'], colorscale='Viridis', showscale=True), dimensions=dims))
    fig.update_layout(title="📐 Parallel Coords / 平行坐标", template="plotly_dark", height=500)
    return fig


# ==================== Time Series ====================
def plot_waterfall(df, column="total", theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    if column not in df.columns:
        fig = go.Figure(); fig.add_annotation(text=f"'{column}' not found", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    changes = df[column].diff().fillna(df[column].iloc[0])
    n = min(20, len(changes)); changes = changes.tail(n); dates = df['date'].tail(n)
    measure = ["absolute"] + ["relative"]*(len(changes)-1)
    fig = go.Figure(go.Waterfall(orientation="v", measure=measure,
        x=[pd.to_datetime(d).strftime('%Y-%m') for d in dates], y=changes.values,
        increasing={"marker":{"color":colors[0]}}, decreasing={"marker":{"color":colors[1]}}))
    fig.update_layout(title=f"📊 Waterfall / 瀑布图 - {column}", template="plotly_dark", height=450)
    return fig


def plot_seasonality(df, column="total", theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    if column not in df.columns:
        fig = go.Figure(); fig.add_annotation(text=f"'{column}' not found", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    dc = df.copy(); dc['date'] = pd.to_datetime(dc['date'], errors='coerce'); dc['month'] = dc['date'].dt.month
    monthly = dc.groupby('month')[column].agg(['mean','std']).reset_index()
    months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Polar/极坐标","Bar/柱状图"], specs=[[{"type":"polar"},{"type":"xy"}]])
    fig.add_trace(go.Barpolar(r=monthly['mean'], theta=months[:len(monthly)], marker_color=colors[0], opacity=0.8), row=1, col=1)
    fig.add_trace(go.Bar(x=months[:len(monthly)], y=monthly['mean'],
                         error_y=dict(type='data', array=monthly['std'].fillna(0)), marker_color=colors[1]), row=1, col=2)
    fig.update_layout(title=f"📅 Seasonality / 季节性 - {column}", template="plotly_dark", height=450, showlegend=False)
    return fig


def plot_cumulative_returns(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    indices = [c for c in ["total","NQ","DJ"] if c in df.columns]
    fig = go.Figure()
    dates = pd.to_datetime(df['date'], errors='coerce')
    for i, col in enumerate(indices):
        s = pd.to_numeric(df[col], errors="coerce").ffill().fillna(50)
        cum = (s / s.iloc[0] - 1) * 100 if s.iloc[0] != 0 else s
        fig.add_trace(go.Scatter(x=dates, y=cum, name=col, line=dict(color=colors[i%len(colors)], width=2)))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(title="📈 Cumulative Returns / 累计收益", template="plotly_dark", height=450, yaxis_title="Return%", hovermode="x unified")
    return fig


def plot_rolling_sharpe(df, column="total", window=10, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    if column not in df.columns:
        fig = go.Figure(); fig.add_annotation(text=f"'{column}' not found", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    s = pd.to_numeric(df[column], errors="coerce").pct_change().dropna()
    ew = min(window, max(3, len(s)//3))
    rm = s.rolling(ew, min_periods=max(1,ew//2)).mean()
    rs = s.rolling(ew, min_periods=max(1,ew//2)).std()
    sharpe = (rm / (rs + 1e-8)) * np.sqrt(ew)
    dates = pd.to_datetime(df['date'], errors='coerce').iloc[1:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates[:len(sharpe)], y=sharpe, name=f"Sharpe({ew})",
                              line=dict(color=colors[0], width=2), fill='tozeroy', fillcolor='rgba(0,255,170,0.15)'))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_hline(y=1, line_dash="dot", line_color=colors[2], annotation_text="Good/良好")
    fig.update_layout(title=f"📊 Rolling Sharpe / 滚动夏普 (w={ew})", template="plotly_dark", height=400, hovermode="x unified")
    return fig


# ==================== NEW: Risk Charts ====================
def plot_drawdown(df, column="total", theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    if column not in df.columns:
        fig = go.Figure(); fig.add_annotation(text=f"'{column}' not found", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    s = pd.to_numeric(df[column], errors="coerce").ffill().fillna(50)
    peak = s.cummax()
    dd = (s - peak) / (peak + 1e-6) * 100
    dates = pd.to_datetime(df['date'], errors='coerce')
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6,0.4],
                        subplot_titles=[f"{column} Price/价格", "Drawdown%/回撤率"])
    fig.add_trace(go.Scatter(x=dates, y=s, name=column, line=dict(color=colors[0], width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=peak, name="Peak/峰值", line=dict(color=colors[3], dash="dot", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=dd, fill='tozeroy', name="Drawdown/回撤",
                              fillcolor='rgba(255,85,85,0.3)', line=dict(color=colors[1], width=1.5)), row=2, col=1)
    max_dd = dd.min()
    max_dd_idx = dd.idxmin()
    if pd.notna(max_dd_idx) and max_dd_idx < len(dates):
        fig.add_annotation(x=dates.iloc[max_dd_idx], y=max_dd, text=f"Max DD:{max_dd:.1f}%",
                          showarrow=True, arrowhead=2, row=2, col=1, font=dict(color=colors[1]))
    fig.update_layout(title="📉 Drawdown / 回撤分析", template="plotly_dark", height=600, hovermode="x unified")
    return fig


def plot_volatility_cone(df, column="total", theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    if column not in df.columns:
        fig = go.Figure(); fig.add_annotation(text=f"'{column}' not found", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    s = pd.to_numeric(df[column], errors="coerce").pct_change().dropna()
    if len(s) < 10:
        fig = go.Figure(); fig.add_annotation(text="Need >=10 points", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    windows = [w for w in [3,5,10,15,20] if w < len(s)]
    if not windows: windows = [min(3, len(s)-1)]
    pctls = [10,25,50,75,90]
    cone = {}
    for w in windows:
        rv = s.rolling(w, min_periods=max(1,w//2)).std() * np.sqrt(w) * 100
        rv = rv.dropna()
        if rv.empty: continue
        cone[w] = {p: np.percentile(rv, p) for p in pctls}
    if not cone:
        fig = go.Figure(); fig.add_annotation(text="Cannot compute", showarrow=False); fig.update_layout(template="plotly_dark"); return fig
    fig = go.Figure()
    wl = [str(w) for w in cone]
    for pl, ph, op in [(10,90,0.15),(25,75,0.25)]:
        yl = [cone[w][pl] for w in cone]; yh = [cone[w][ph] for w in cone]
        fig.add_trace(go.Scatter(x=wl+wl[::-1], y=yh+yl[::-1], fill='toself',
                                  fillcolor=f'rgba(0,255,170,{op})', line=dict(color='rgba(0,0,0,0)'), name=f'P{pl}-P{ph}'))
    fig.add_trace(go.Scatter(x=wl, y=[cone[w][50] for w in cone], mode='lines+markers',
                              name='Median/中位数', line=dict(color=colors[0], width=3), marker=dict(size=10)))
    cvols = {w: s.rolling(w, min_periods=max(1,w//2)).std().iloc[-1]*np.sqrt(w)*100 for w in cone}
    fig.add_trace(go.Scatter(x=wl, y=[cvols[w] for w in cone], mode='lines+markers',
                              name='Current/当前', line=dict(color=colors[1], width=3, dash='dash'), marker=dict(size=10, symbol='diamond')))
    fig.update_layout(title="📊 Volatility Cone / 波动锥", template="plotly_dark", height=500,
                      xaxis_title="Window/窗口", yaxis_title="Volatility%/波动率%")
    return fig


# ==================== Health Dashboard ====================
def plot_data_health_dashboard(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    cc = [c for c in ["total","NQ","DJ","CPH","AVI","AMI","p","c","r","e","g"] if c in df.columns]
    completeness = {c: df[c].notna().sum()/len(df)*100 if len(df)>0 else 0 for c in cc}
    outliers = {}
    for c in cc:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) < 4: outliers[c] = 0; continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75); iqr = q3-q1
        outliers[c] = int(((s < q1-1.5*iqr)|(s > q3+1.5*iqr)).sum())
    fig = make_subplots(rows=2, cols=2,
        subplot_titles=["Completeness/完整性","Outliers/异常值","Ranges/取值范围","Missing/缺失"],
        specs=[[{"type":"bar"},{"type":"bar"}],[{"type":"box"},{"type":"heatmap"}]])
    fig.add_trace(go.Bar(x=list(completeness.keys()), y=list(completeness.values()),
        marker_color=[colors[0] if v>80 else colors[1] if v>50 else '#ff0000' for v in completeness.values()], name="Complete%"), row=1, col=1)
    fig.add_trace(go.Bar(x=list(outliers.keys()), y=list(outliers.values()), marker_color=colors[3], name="Outliers"), row=1, col=2)
    for i, c in enumerate(cc[:6]):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty: continue
        fig.add_trace(go.Box(y=s, name=c, marker_color=colors[i%len(colors)], boxmean='sd'), row=2, col=1)
    mm = df[cc].isna().astype(int).values
    if mm.shape[0] > 50: mm = mm[::mm.shape[0]//50]
    fig.add_trace(go.Heatmap(z=mm.T, y=cc, colorscale=[[0,'#1a1a2e'],[1,'#ff5555']], showscale=False), row=2, col=2)
    fig.update_layout(title="🏥 Health Dashboard / 健康仪表盘", template="plotly_dark", height=700, showlegend=False)
    return fig


# ==================== Enhanced K-line ====================
def plot_enhanced_candlestick(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.5,0.2,0.15,0.15], subplot_titles=["K-line/K线","Volume/论文","MACD","RSI"])
    dp = df.copy()
    for c in ['open','high','low','close','p']:
        if c not in dp.columns: dp[c] = _safe_series(dp, 'total', 50) if c != 'p' else 0
    dp['change'] = dp['close']-dp['open']
    dp['change_pct'] = (dp['change']/(dp['open']+1e-6)*100).round(2)
    dp['MA5'] = dp['close'].rolling(5, min_periods=1).mean()
    dp['MA10'] = dp['close'].rolling(10, min_periods=1).mean()
    dp['MA20'] = dp['close'].rolling(20, min_periods=1).mean()
    bbs = dp['close'].rolling(20, min_periods=1).std().fillna(0)
    dp['BB_upper'] = dp['MA20']+2*bbs; dp['BB_lower'] = dp['MA20']-2*bbs
    e12 = dp['close'].ewm(span=12, adjust=False).mean(); e26 = dp['close'].ewm(span=26, adjust=False).mean()
    dp['MACD'] = e12-e26; dp['MACD_sig'] = dp['MACD'].ewm(span=9, adjust=False).mean(); dp['MACD_hist'] = dp['MACD']-dp['MACD_sig']
    delta = dp['close'].diff()
    gain = delta.where(delta>0,0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta<0,0)).rolling(14, min_periods=1).mean()
    dp['RSI'] = 100-(100/(1+gain/(loss+1e-6)))

    hover = []
    for _, r in dp.iterrows():
        dt = pd.to_datetime(r.get('date','')).strftime('%Y-%m-%d') if pd.notna(r.get('date')) else ''
        hover.append(f"<b>{dt}</b><br>O:{r['open']:.2f} C:{r['close']:.2f}<br>H:{r['high']:.2f} L:{r['low']:.2f}<br>"
                     f"Chg:{r['change']:+.2f}({r['change_pct']:+.1f}%)<br>NQ:{r.get('NQ',0):.1f} DJ:{r.get('DJ',0):.1f} CPH:{r.get('CPH',0):.1f}")

    fig.add_trace(go.Candlestick(x=dp['date'], open=dp['open'], high=dp['high'], low=dp['low'], close=dp['close'],
                                  name="K-line", increasing_line_color=colors[0], decreasing_line_color=colors[1],
                                  hovertext=hover, hoverinfo="text"), row=1, col=1)
    for nm, cn, clr, ds in [("MA5","MA5","#ffff00",None),("MA10","MA10","#ff9900",None),("MA20","MA20","#ff00ff",None),
                             ("BB↑","BB_upper","rgba(100,100,255,0.5)","dot"),("BB↓","BB_lower","rgba(100,100,255,0.5)","dot")]:
        fig.add_trace(go.Scatter(x=dp['date'], y=dp[cn], name=nm, line=dict(color=clr, width=1, dash=ds)), row=1, col=1)

    vc = [colors[0] if c>=o else colors[1] for c,o in zip(dp['close'], dp['open'])]
    fig.add_trace(go.Bar(x=dp['date'], y=dp['p'], name='Papers', marker_color=vc, opacity=0.7), row=2, col=1)

    mc = [colors[0] if v>=0 else colors[1] for v in dp['MACD_hist']]
    fig.add_trace(go.Bar(x=dp['date'], y=dp['MACD_hist'], name='MACD Hist', marker_color=mc, opacity=0.7), row=3, col=1)
    fig.add_trace(go.Scatter(x=dp['date'], y=dp['MACD'], name='MACD', line=dict(color=colors[2], width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=dp['date'], y=dp['MACD_sig'], name='Signal', line=dict(color=colors[3], width=1.5)), row=3, col=1)

    fig.add_trace(go.Scatter(x=dp['date'], y=dp['RSI'], name='RSI', line=dict(color=colors[4], width=2)), row=4, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=4, col=1)

    fig.update_layout(title="📈 Enhanced K-line / 增强K线", template="plotly_dark", height=900,
                      hovermode='x unified', xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02, x=0))
    return fig
