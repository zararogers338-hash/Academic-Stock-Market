# indices_calculator.py
import pandas as pd
import numpy as np

EPS = 1e-6

def compute_base_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算学术股市的所有基础指标
    
    输入数据需要包含以下列：
    - date: 日期
    - p: 论文数量
    - c: 引用数
    - r: 综述比例
    - e: 实证研究比例
    - g: 基尼系数（引用集中度）
    - n_new: 新作者数量
    - x: 社交媒体热度
    - d: 领域持续时间
    
    输出指标：
    - NQ: 创新活力指数 (类似纳斯达克)
    - DJ: 研究稳健指数 (类似道琼斯)
    - CPH: 跟风泡沫指数 (Copy-Paste-Hype)
    - AVI: 学术波动指数
    - AMI: 学术动量指数
    - AFGI: 学术恐惧贪婪指数
    - total: 综合指数
    """
    df = df.copy().sort_values("date").reset_index(drop=True)
    
    # 确保所有必要列存在且为数值
    for c in ["p", "c", "r", "e", "g", "n_new", "x", "d"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0)

    # ========== 中间指标计算 ==========
    
    # HAF: 热度调整因子 (Hype Adjustment Factor)
    df["HAF"] = (df["r"] / df["e"].replace(0, EPS)).clip(0, 10)
    
    # CMR: 引用动量比率 (Citation Momentum Ratio)
    df["CMR"] = (df["c"] / df["p"].replace(0, EPS)).clip(0, None)
    
    # EM: 新兴度指标 (Emergence Metric)
    df["EM"] = (df["n_new"] / df["p"].replace(0, EPS)) * np.log1p(np.abs(df["x"]))
    
    # CEI: 引用平等指数 (Citation Equality Index)
    df["CEI"] = (1 - df["g"]).clip(0, 1)

    # LP: 持久度指标 (Longevity Parameter)
    years_window = max(((df["date"].max() - df["date"].min()).days / 365.25), 1.0)
    df["LP"] = (df["d"] / years_window).clip(0, 1)

    # ========== 主要指数计算 ==========
    
    # NQ: 创新活力指数
    max_cmr_recent = df["CMR"].cummax().replace(0, 1)
    inv_haf = 1 / np.maximum(0.1, (1 - df["HAF"])).clip(0, 5)
    inv_haf_norm = (inv_haf - inv_haf.min()) / (inv_haf.max() - inv_haf.min() + EPS)

    df["NQ"] = 100 * (0.50 * df["EM"] + 0.30 * inv_haf_norm + 0.20 * (df["CMR"] / max_cmr_recent))

    # DJ: 研究稳健指数
    df["CMR_lag5"] = df["CMR"].shift(5).fillna(df["CMR"])
    df["DJ"] = 100 * (0.45 * df["LP"] + 0.35 * df["CEI"] + 0.20 * np.minimum(1.0, df["CMR"] / df["CMR_lag5"].replace(0, 1)))

    # CPH: 跟风泡沫指数
    df["CPH"] = 100 * (0.50 * df["HAF"] + 0.30 * df["g"] + 0.20 * np.maximum(0.0, df["x"] - df["EM"]))

    # AVI: 学术波动指数
    df["AVI"] = 100 * np.sqrt((df["NQ"].diff().fillna(0)**2 + df["DJ"].diff().fillna(0)**2 + df["CPH"].diff().fillna(0)**2)) / 3

    # AMI: 学术动量指数
    df["AMI"] = 100 * (
        0.6 * (df["NQ"] - df["NQ"].shift(3).fillna(df["NQ"])) / (df["NQ"].shift(3).fillna(df["NQ"]) + EPS) +
        0.3 * (df["EM"] - df["EM"].shift(3).fillna(df["EM"])) / (df["EM"].shift(3).fillna(df["EM"]) + EPS) -
        0.1 * (df["CPH"] - df["CPH"].shift(3).fillna(df["CPH"]))
    ).clip(0, 100)

    # AFGI: 学术恐惧贪婪指数
    df["AFGI"] = 50 + 25 * (df["NQ"] / 50 - 1) - 15 * (df["CPH"] / 70) + 10 * (1 - df["DJ"] / 80) + \
                 20 * np.sign(df["AMI"] - 50) * np.minimum(1.0, np.abs(df["AMI"] - 50) / 50)

    # total: 综合指数
    df["total"] = 0.40 * df["NQ"] + 0.35 * df["DJ"] + 0.25 * (100 - df["CPH"])

    # K线数据
    df["open"] = df["total"].shift(1).fillna(df["total"].iloc[0])
    df["close"] = df["total"]
    rng = df["AVI"].rolling(5, min_periods=1).mean().fillna(df["AVI"].mean())
    df["high"] = df[["open", "close"]].max(axis=1) + 0.15 * rng
    df["low"] = df[["open", "close"]].min(axis=1) - 0.15 * rng

    return df

def add_technical_indicators(df: pd.DataFrame, selected: list) -> pd.DataFrame:
    """添加技术分析指标"""
    close = df["close"]
    if "SMA20" in selected:
        df["SMA20"] = close.rolling(20, min_periods=1).mean()
    if "EMA12" in selected:
        df["EMA12"] = close.ewm(span=12, adjust=False).mean()
    if "MACD" in selected:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_hist"] = df["MACD"] - df["MACD_signal"]
    if "RSI" in selected:
        delta = close.diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        ma_up = up.rolling(14, min_periods=1).mean()
        ma_down = down.rolling(14, min_periods=1).mean()
        rs = ma_up / (ma_down + 1e-6)
        df["RSI"] = 100 - (100 / (1 + rs))
    if "BB" in selected:
        sma20 = close.rolling(20, min_periods=1).mean()
        std20 = close.rolling(20, min_periods=1).std()
        df["BB_upper"] = sma20 + 2 * std20
        df["BB_mid"] = sma20
        df["BB_lower"] = sma20 - 2 * std20
    return df

def apply_custom_weights(df: pd.DataFrame, w_nq: float, w_dj: float, w_cph: float) -> pd.DataFrame:
    """应用自定义权重重新计算综合指数"""
    df["total"] = w_nq * df["NQ"] + w_dj * df["DJ"] + w_cph * (100 - df["CPH"])
    df["open"] = df["total"].shift(1).fillna(df["total"].iloc[0])
    df["close"] = df["total"]
    rng = df["AVI"].rolling(5, min_periods=1).mean().fillna(df["AVI"].mean())
    df["high"] = df[["open", "close"]].max(axis=1) + 0.15 * rng
    df["low"] = df[["open", "close"]].min(axis=1) - 0.15 * rng
    return df
