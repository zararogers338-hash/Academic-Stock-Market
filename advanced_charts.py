# advanced_charts.py - Advanced Chart Analysis Module v5
# 高级图表分析模块 - 新增气泡图、漏斗图、仪表盘、渐变面积图、滚动波动率
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

THEME_COLORS = {
    "neon": ["#00ffaa","#ff5555","#55ff77","#ffdd55","#aa00ff","#00aaff","#ff77aa","#77ffaa"],
}
DEFAULT_THEME = "neon"

def get_theme_colors(theme=DEFAULT_THEME):
    return THEME_COLORS.get(theme, THEME_COLORS[DEFAULT_THEME])

def _safe_col(df, col, default=50.0):
    if col in df.columns:
        v = df[col].iloc[-1]
        return float(v) if pd.notna(v) else default
    return default

# ==================== Distribution ====================

def plot_distribution_histogram(df, columns=None, bins=30, theme=DEFAULT_THEME):
    if columns is None: columns = ["total","NQ","DJ","CPH"]
    columns = [c for c in columns if c in df.columns][:4]
    colors = get_theme_colors(theme)
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f"{c} Distribution / 分布" for c in columns],
        vertical_spacing=0.12, horizontal_spacing=0.1)
    for i, col in enumerate(columns):
        r, c_pos = divmod(i, 2)
        data = df[col].dropna()
        fig.add_trace(go.Histogram(x=data, nbinsx=bins, name=col, marker_color=colors[i%len(colors)], opacity=0.75,
            hovertemplate=f"{col}<br>Range/区间: %{{x}}<br>Count/频数: %{{y}}<extra></extra>"), row=r+1, col=c_pos+1)
        fig.add_vline(x=data.mean(), line_dash="dash", line_color="white",
            annotation_text=f"Mean/均值: {data.mean():.2f}", row=r+1, col=c_pos+1)
    fig.update_layout(title="📊 Index Distribution / 指数分布直方图", template="plotly_dark", height=600, showlegend=True)
    return fig

def plot_box_violin(df, columns=None, plot_type="both", theme=DEFAULT_THEME):
    if columns is None: columns = ["total","NQ","DJ","CPH","AVI","AMI"]
    columns = [c for c in columns if c in df.columns]
    colors = get_theme_colors(theme)
    fig = go.Figure()
    for i, col in enumerate(columns):
        if plot_type in ["violin","both"]:
            fig.add_trace(go.Violin(y=df[col], name=col, box_visible=(plot_type=="both"),
                meanline_visible=True, fillcolor=colors[i%len(colors)], opacity=0.6, line_color="white"))
        elif plot_type == "box":
            fig.add_trace(go.Box(y=df[col], name=col, marker_color=colors[i%len(colors)], boxmean='sd'))
    fig.update_layout(title="📦 Box/Violin Plot / 箱线图", template="plotly_dark", height=500, yaxis_title="Value / 值")
    return fig

# ==================== Composition ====================

def plot_composition_pie(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    w = {"NQ": 0.40, "DJ": 0.35, "CPH_inv": 0.25}
    contributions = {
        "NQ (Innovation/创新)": _safe_col(df,"NQ") * w["NQ"],
        "DJ (Stability/稳健)": _safe_col(df,"DJ") * w["DJ"],
        "100-CPH (Non-bubble/非泡沫)": (100-_safe_col(df,"CPH")) * w["CPH_inv"]
    }
    fig = make_subplots(rows=1, cols=2, specs=[[{"type":"pie"},{"type":"pie"}]],
        subplot_titles=["Weighted / 加权贡献","Sub-index / 子指数"])
    fig.add_trace(go.Pie(labels=list(contributions.keys()), values=list(contributions.values()),
        hole=0.4, marker_colors=colors[:3], textinfo='label+percent'), row=1, col=1)
    sub = {k: _safe_col(df, k) for k in ["NQ","DJ","CPH","AVI","AMI"]}
    fig.add_trace(go.Pie(labels=list(sub.keys()), values=list(sub.values()),
        hole=0.3, marker_colors=colors[:5], textinfo='label+value'), row=1, col=2)
    fig.update_layout(title="🥧 Composition / 指数构成", template="plotly_dark", height=450)
    return fig

def plot_nightingale_rose(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    dc = df.copy(); dc['year'] = pd.to_datetime(dc['date']).dt.year
    yearly = dc.groupby('year').agg({'total':'mean','p':'sum'}).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Barpolar(r=yearly['p'], theta=yearly['year'].astype(str), name='Papers/论文',
        marker_color=colors[0], opacity=0.8))
    scale = yearly['p'].max()/100 if yearly['p'].max()>0 else 1
    fig.add_trace(go.Barpolar(r=yearly['total']*scale, theta=yearly['year'].astype(str),
        name='Index/指数(scaled)', marker_color=colors[1], opacity=0.6, customdata=yearly['total']))
    fig.update_layout(title="🌹 Rose Chart / 玫瑰图", template="plotly_dark", height=550,
        polar=dict(radialaxis=dict(visible=True)), showlegend=True)
    return fig

def plot_treemap(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    labels = ["Academic Index/学术指数","Innovation/创新","Stability/稳健","Risk/风险","NQ","EM","DJ","LP","CPH","AVI"]
    parents = ["","Academic Index/学术指数"]*3 + ["Innovation/创新"]*2 + ["Stability/稳健"]*2 + ["Risk/风险"]*2
    values = [100, 40, 35, 25, _safe_col(df,"NQ"), 25, _safe_col(df,"DJ"), 25, _safe_col(df,"CPH"), _safe_col(df,"AVI",10)*2]
    fig = go.Figure(go.Treemap(labels=labels, parents=parents, values=values,
        marker_colors=["#1a1a2e"]+colors[:9], textinfo="label+value", pathbar=dict(visible=True)))
    fig.update_layout(title="🌳 Treemap / 树状图", template="plotly_dark", height=500)
    return fig

# ==================== Relationship ====================

def plot_correlation_heatmap(df, theme=DEFAULT_THEME):
    nc = [c for c in ["total","NQ","DJ","CPH","AVI","AMI","AFGI","p","c"] if c in df.columns]
    if not nc: nc = df.select_dtypes(include=[np.number]).columns.tolist()[:8]
    corr = df[nc].corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns,
        colorscale='RdBu_r', zmid=0, text=np.round(corr.values,2), texttemplate='%{text}', textfont={"size":11},
        hovertemplate="%{x} vs %{y}<br>r=%{z:.3f}<extra></extra>"))
    fig.update_layout(title="🔥 Correlation Heatmap / 相关性热力图", template="plotly_dark", height=550)
    return fig

def plot_scatter_matrix(df, columns=None, theme=DEFAULT_THEME):
    if columns is None: columns = ["total","NQ","DJ","CPH"]
    columns = [c for c in columns if c in df.columns]
    fig = px.scatter_matrix(df, dimensions=columns, title="📊 Scatter Matrix / 散点矩阵")
    fig.update_traces(diagonal_visible=False, marker=dict(size=5, opacity=0.6))
    fig.update_layout(template="plotly_dark", height=700)
    return fig

# ==================== Multi-dimensional ====================

def plot_radar_chart(df, periods=None, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    if periods is None:
        n = len(df); periods = [n-1, n//2, 0] if n>2 else list(range(n))
    cats = ["NQ","DJ","100-CPH","Stability/稳定","Momentum/动量"]
    fig = go.Figure()
    for i, idx in enumerate(periods):
        if idx >= len(df): continue
        row = df.iloc[idx]
        ds = pd.to_datetime(row['date']).strftime('%Y-%m') if 'date' in row.index else f"P{idx}"
        vals = [row.get("NQ",50), row.get("DJ",50), 100-row.get("CPH",50), 100-row.get("AVI",10)*2, row.get("AMI",50)]
        fig.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]], fill='toself',
            fillcolor=colors[i%len(colors)], opacity=0.3, line_color=colors[i%len(colors)], name=ds))
    fig.update_layout(title="🎯 Radar / 雷达图", template="plotly_dark", height=500,
        polar=dict(radialaxis=dict(visible=True, range=[0,100])))
    return fig

def plot_parallel_coordinates(df, theme=DEFAULT_THEME):
    dp = df.copy(); dp['time_idx'] = range(len(dp))
    dims = [dict(range=[dp[c].min(),dp[c].max()], label=c, values=dp[c])
            for c in ["total","NQ","DJ","CPH","AVI","AMI"] if c in dp.columns]
    fig = go.Figure(go.Parcoords(line=dict(color=dp['time_idx'], colorscale='Viridis', showscale=True), dimensions=dims))
    fig.update_layout(title="📐 Parallel Coordinates / 平行坐标", template="plotly_dark", height=500)
    return fig

# ==================== Time Series ====================

def plot_waterfall(df, column="total", theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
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
    dc = df.copy(); dc['date'] = pd.to_datetime(dc['date']); dc['month'] = dc['date'].dt.month
    monthly = dc.groupby('month')[column].agg(['mean','std','count']).reset_index()
    ml = [f"M{m}" for m in range(1,13)]
    fig = make_subplots(rows=1, cols=2, specs=[[{"type":"polar"},{"type":"xy"}]],
        subplot_titles=["Monthly Polar / 月度极坐标","Monthly Bar / 月度柱状"])
    fig.add_trace(go.Barpolar(r=monthly['mean'], theta=ml[:len(monthly)], marker_color=colors[0], opacity=0.8), row=1, col=1)
    fig.add_trace(go.Bar(x=ml[:len(monthly)], y=monthly['mean'],
        error_y=dict(type='data', array=monthly['std'].fillna(0)), marker_color=colors[1]), row=1, col=2)
    fig.update_layout(title=f"📅 Seasonality / 季节性 - {column}", template="plotly_dark", height=450)
    return fig

# ==================== NEW v5 Charts ====================

def plot_bubble_chart(df, theme=DEFAULT_THEME):
    """Bubble Chart / 气泡图: X=NQ, Y=DJ, Size=Papers, Color=CPH"""
    dp = df.copy(); dp['ds'] = pd.to_datetime(dp['date']).dt.strftime('%Y-%m')
    pn = (dp['p']-dp['p'].min())/(dp['p'].max()-dp['p'].min()+1e-6)*40+5
    fig = go.Figure(go.Scatter(
        x=dp.get('NQ', pd.Series([50]*len(dp))), y=dp.get('DJ', pd.Series([50]*len(dp))),
        mode='markers', text=dp['ds'],
        marker=dict(size=pn, color=dp.get('CPH', pd.Series([50]*len(dp))),
            colorscale='RdYlGn_r', showscale=True, colorbar=dict(title="CPH"), line=dict(width=1,color='white'), opacity=0.7),
        customdata=np.column_stack([dp['p'], dp.get('total',[50]*len(dp))]),
        hovertemplate="<b>%{text}</b><br>NQ: %{x:.2f}<br>DJ: %{y:.2f}<br>Papers: %{customdata[0]:.0f}<br>Total: %{customdata[1]:.2f}<extra></extra>"))
    fig.update_layout(title="🫧 Bubble / 气泡图 - Innovation vs Stability", template="plotly_dark", height=600,
        xaxis_title="NQ (Innovation / 创新)", yaxis_title="DJ (Stability / 稳健)")
    return fig

def plot_funnel_chart(df, theme=DEFAULT_THEME):
    """Funnel Chart / 漏斗图: Research impact funnel"""
    colors = get_theme_colors(theme)
    tp = df['p'].sum()
    cited = tp * (1 - df.get('g', pd.Series([0.35]*len(df))).mean())
    stages = [f"Published / 发表 ({tp:.0f})", f"Cited / 被引 ({cited:.0f})",
              f"High-Impact / 高影响 ({tp*0.2:.0f})", f"Top 5% / 顶级 ({tp*0.05:.0f})"]
    vals = [tp, cited, tp*0.2, tp*0.05]
    fig = go.Figure(go.Funnel(y=stages, x=vals, textposition="inside", textinfo="value+percent initial",
        marker=dict(color=colors[:4])))
    fig.update_layout(title="🔽 Impact Funnel / 影响力漏斗", template="plotly_dark", height=500)
    return fig

def plot_gauge_dashboard(df, theme=DEFAULT_THEME):
    """Gauge Dashboard / 仪表盘"""
    indicators = [
        ("NQ","Innovation/创新",0,100,[[0,30,"#f44"],[30,70,"#fa0"],[70,100,"#0f8"]]),
        ("DJ","Stability/稳健",0,100,[[0,30,"#f44"],[30,70,"#fa0"],[70,100,"#0f8"]]),
        ("CPH","Bubble/泡沫",0,100,[[0,30,"#0f8"],[30,70,"#fa0"],[70,100,"#f44"]]),
        ("AFGI","Sentiment/情绪",0,100,[[0,25,"#f44"],[25,50,"#fa0"],[50,75,"#8f0"],[75,100,"#0f8"]]),
    ]
    fig = make_subplots(rows=2, cols=2, specs=[[{"type":"indicator"}]*2]*2)
    pos = [(1,1),(1,2),(2,1),(2,2)]
    for i, (col, label, mn, mx, steps) in enumerate(indicators):
        val = _safe_col(df, col)
        r, c = pos[i]
        fig.add_trace(go.Indicator(mode="gauge+number+delta", value=val,
            delta={'reference': df[col].mean() if col in df.columns else 50, 'relative':True, 'valueformat':'.1%'},
            gauge={'axis':{'range':[mn,mx]}, 'bar':{'color':"#fff"},
                   'steps':[{'range':[s[0]*mx/100,s[1]*mx/100],'color':s[2]} for s in steps],
                   'threshold':{'line':{'color':'white','width':2},'thickness':0.75,'value':val}},
            title={'text':f"<b>{col}</b>"}), row=r, col=c)
    fig.update_layout(title="🎛️ Gauge Dashboard / 仪表盘", template="plotly_dark", height=600)
    return fig

def plot_gradient_area(df, theme=DEFAULT_THEME):
    """Gradient Area Chart / 渐变面积图"""
    colors = get_theme_colors(theme)
    fig = go.Figure()
    for col, name, color in [("total","Total/综合",colors[0]),("NQ","NQ",colors[1]),("DJ","DJ",colors[2]),("CPH","CPH",colors[3])]:
        if col not in df.columns: continue
        hx = color.lstrip('#')
        rgba = f"rgba({int(hx[:2],16)},{int(hx[2:4],16)},{int(hx[4:6],16)},0.15)" if len(hx)==6 else "rgba(0,255,170,0.15)"
        fig.add_trace(go.Scatter(x=df['date'], y=df[col], name=name,
            fill='tonexty' if col!="total" else 'tozeroy', mode='lines',
            line=dict(width=2, color=color), fillcolor=rgba,
            hovertemplate=f"<b>{name}</b><br>%{{x|%Y-%m}}: %{{y:.2f}}<extra></extra>"))
    fig.update_layout(title="🌊 Gradient Area / 渐变面积图", template="plotly_dark", height=500,
        xaxis_title="Date / 日期", yaxis_title="Value / 值", hovermode="x unified")
    return fig

def plot_rolling_volatility(df, theme=DEFAULT_THEME):
    """Rolling Volatility / 滚动波动率"""
    colors = get_theme_colors(theme)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=["Rolling Volatility / 波动率","Rolling Sharpe / 夏普比率"], vertical_spacing=0.1)
    for col, name, color in [("total","Total",colors[0]),("NQ","NQ",colors[1])]:
        if col not in df.columns: continue
        ret = df[col].pct_change().fillna(0)
        for w, dash in [(5,"solid"),(10,"dash"),(20,"dot")]:
            vol = ret.rolling(w, min_periods=1).std() * np.sqrt(12) * 100
            fig.add_trace(go.Scatter(x=df['date'], y=vol, name=f"{name} Vol-{w}",
                line=dict(color=color, width=1.5, dash=dash)), row=1, col=1)
        rm = ret.rolling(10, min_periods=1).mean()
        rs = ret.rolling(10, min_periods=1).std().replace(0, 1e-6)
        sharpe = rm / rs * np.sqrt(12)
        fig.add_trace(go.Scatter(x=df['date'], y=sharpe, name=f"{name} Sharpe",
            line=dict(color=color, width=2)), row=2, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
    fig.update_layout(title="📉 Rolling Risk / 滚动风险分析", template="plotly_dark", height=600)
    return fig

# ==================== Enhanced K-Line ====================

def plot_enhanced_candlestick(df, theme=DEFAULT_THEME):
    colors = get_theme_colors(theme)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.5,0.2,0.15,0.15], subplot_titles=["K-Line / K线","Volume/论文","MACD","RSI"])
    dp = df.copy()
    dp['change'] = dp['close'] - dp['open']
    dp['change_pct'] = (dp['change'] / dp['open'].replace(0,1) * 100).round(2)
    for ma, clr in [(5,'#ff0'),(10,'#f90'),(20,'#f0f')]:
        dp[f'MA{ma}'] = dp['close'].rolling(ma, min_periods=1).mean()
    dp['BB_mid'] = dp['close'].rolling(20, min_periods=1).mean()
    bs = dp['close'].rolling(20, min_periods=1).std().fillna(0)
    dp['BB_upper'], dp['BB_lower'] = dp['BB_mid']+2*bs, dp['BB_mid']-2*bs
    e12 = dp['close'].ewm(span=12, adjust=False).mean()
    e26 = dp['close'].ewm(span=26, adjust=False).mean()
    dp['MACD'] = e12-e26; dp['MACD_sig'] = dp['MACD'].ewm(span=9, adjust=False).mean()
    dp['MACD_hist'] = dp['MACD']-dp['MACD_sig']
    delta = dp['close'].diff()
    gain = delta.where(delta>0,0).rolling(14,min_periods=1).mean()
    loss = (-delta.where(delta<0,0)).rolling(14,min_periods=1).mean()
    dp['RSI'] = 100 - 100/(1+gain/(loss+1e-6))

    hover = []
    for _, row in dp.iterrows():
        ds = pd.to_datetime(row['date']).strftime('%Y-%m-%d')
        hover.append(f"<b>📅 {ds}</b><br>Open/开: {row['open']:.2f} | Close/收: {row['close']:.2f}<br>"
                     f"High/高: {row['high']:.2f} | Low/低: {row['low']:.2f}<br>"
                     f"Change/涨跌: {row['change']:+.2f} ({row['change_pct']:+.2f}%)<br>"
                     f"NQ:{row.get('NQ',0):.1f} DJ:{row.get('DJ',0):.1f} CPH:{row.get('CPH',0):.1f}")

    fig.add_trace(go.Candlestick(x=dp['date'], open=dp['open'], high=dp['high'], low=dp['low'], close=dp['close'],
        name="K-Line", increasing_line_color=colors[0], decreasing_line_color=colors[1],
        hovertext=hover, hoverinfo="text"), row=1, col=1)
    for ma, clr in [(5,'#ff0'),(10,'#f90'),(20,'#f0f')]:
        fig.add_trace(go.Scatter(x=dp['date'], y=dp[f'MA{ma}'], name=f'MA{ma}', line=dict(color=clr, width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dp['date'], y=dp['BB_upper'], name='BB↑', line=dict(color='rgba(100,100,255,0.5)', dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=dp['date'], y=dp['BB_lower'], name='BB↓', line=dict(color='rgba(100,100,255,0.5)', dash='dot'),
        fill='tonexty', fillcolor='rgba(100,100,255,0.1)'), row=1, col=1)

    vc = [colors[0] if c>=o else colors[1] for c,o in zip(dp['close'],dp['open'])]
    fig.add_trace(go.Bar(x=dp['date'], y=dp['p'], name='Papers', marker_color=vc, opacity=0.7), row=2, col=1)

    mc = [colors[0] if v>=0 else colors[1] for v in dp['MACD_hist']]
    fig.add_trace(go.Bar(x=dp['date'], y=dp['MACD_hist'], name='MACD Hist', marker_color=mc, opacity=0.7), row=3, col=1)
    fig.add_trace(go.Scatter(x=dp['date'], y=dp['MACD'], name='MACD', line=dict(color=colors[2], width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=dp['date'], y=dp['MACD_sig'], name='Signal', line=dict(color=colors[3], width=1.5)), row=3, col=1)

    fig.add_trace(go.Scatter(x=dp['date'], y=dp['RSI'], name='RSI', line=dict(color=colors[4], width=2)), row=4, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=4, col=1)

    fig.update_layout(title="📈 Enhanced K-Line / 增强K线 (hover for details)", template="plotly_dark",
        height=900, hovermode='x unified', legend=dict(orientation="h", y=1.02), xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text="Index/指数", row=1, col=1)
    fig.update_yaxes(title_text="Papers/论文", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="RSI", row=4, col=1)
    return fig
