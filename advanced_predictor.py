# advanced_predictor.py
# 高级学术股市预测引擎 - 新思维预测方法
"""
本模块实现多种创新预测方法：

1. 基于学术生命周期的预测
2. 引用网络动力学预测
3. 热度-实质背离检测
4. 突破点预测（技术分析思维）
5. 蒙特卡洛模拟
6. 灰色预测 GM(1,1)
7. 小波分解预测
8. 多因子回归预测
9. 马尔可夫链预测
10. 集成深度预测
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

EPS = 1e-6


@dataclass
class AdvancedPrediction:
    """高级预测结果"""
    dates: pd.DatetimeIndex
    values: np.ndarray
    upper_bound: np.ndarray
    lower_bound: np.ndarray
    confidence: float
    method: str
    signals: Dict  # 交易信号
    insights: List[str]  # 洞察解读
    risk_score: float  # 风险评分 0-100


class SignalType(Enum):
    """信号类型"""
    STRONG_BUY = "强烈看涨"
    BUY = "看涨"
    HOLD = "持有观望"
    SELL = "看跌"
    STRONG_SELL = "强烈看跌"


class AdvancedPredictor:
    """
    高级学术股市预测器
    
    整合多种创新预测思维
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy().sort_values("date").reset_index(drop=True)
        self.n = len(df)
        self._preprocess()
    
    def _preprocess(self):
        """预处理数据"""
        self.df["date"] = pd.to_datetime(self.df["date"])
        
        # 确保必要列存在
        for col in ["total", "NQ", "DJ", "CPH", "p", "c"]:
            if col not in self.df.columns:
                self.df[col] = 50.0 if col in ["total", "NQ", "DJ", "CPH"] else 0
        
        # 计算衍生特征
        self._compute_features()
    
    def _compute_features(self):
        """计算高级特征"""
        df = self.df
        
        # 动量特征
        df["momentum_5"] = df["total"].pct_change(5)
        df["momentum_10"] = df["total"].pct_change(10)
        
        # 波动率
        df["volatility_5"] = df["total"].rolling(5, min_periods=1).std()
        df["volatility_20"] = df["total"].rolling(20, min_periods=1).std()
        
        # 趋势强度 (ADX简化版)
        df["trend_strength"] = abs(df["total"].diff(5)) / (df["volatility_5"] + EPS)
        
        # 相对强度
        df["relative_strength"] = df["NQ"] / (df["DJ"] + EPS)
        
        # 泡沫指标
        df["bubble_score"] = df["CPH"] * (1 + df["volatility_5"] / 10)
        
        # 累计引用增速
        if "c" in df.columns and df["c"].sum() > 0:
            df["citation_growth"] = df["c"].pct_change().fillna(0)
        else:
            df["citation_growth"] = 0
        
        self.df = df.fillna(method='ffill').fillna(0)
    
    # ==================== 学术生命周期预测 ====================
    
    def lifecycle_prediction(self, periods: int = 5) -> AdvancedPrediction:
        """
        学术生命周期预测
        
        基于S曲线模型，预测领域发展阶段
        阶段：萌芽期 → 成长期 → 成熟期 → 衰退期
        """
        df = self.df
        
        # 估计当前生命周期阶段
        cum_papers = df["p"].cumsum()
        total_papers = cum_papers.iloc[-1]
        
        # 拟合逻辑斯蒂曲线参数
        t = np.arange(len(df))
        y = cum_papers.values
        
        # 简化的S曲线拟合
        K = total_papers * 2  # 假设上限为当前的2倍
        
        # 计算增长率
        growth_rates = df["p"].pct_change().fillna(0).rolling(3, min_periods=1).mean()
        current_growth = growth_rates.iloc[-1]
        
        # 判断阶段
        if current_growth > 0.2:
            stage = "成长期"
            future_growth = np.linspace(current_growth, current_growth * 0.7, periods)
        elif current_growth > 0.05:
            stage = "成熟期"
            future_growth = np.linspace(current_growth, current_growth * 0.5, periods)
        elif current_growth > 0:
            stage = "稳定期"
            future_growth = np.linspace(current_growth, 0, periods)
        else:
            stage = "衰退期"
            future_growth = np.linspace(current_growth, current_growth * 1.5, periods)
        
        # 预测未来值
        base = df["total"].iloc[-1]
        forecasts = base * (1 + np.cumsum(future_growth * 0.5))
        
        # 生成日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 计算置信区间
        std = df["total"].std()
        upper = forecasts + 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.2)
        lower = forecasts - 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.2)
        
        insights = [
            f"📊 当前生命周期阶段: {stage}",
            f"📈 近期增长率: {current_growth*100:.1f}%",
            f"🎯 预计未来趋势: {'上升' if future_growth.mean() > 0 else '下降或平稳'}"
        ]
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.7,
            method="lifecycle",
            signals={"stage": stage, "growth": current_growth},
            insights=insights,
            risk_score=30 if stage == "成长期" else 50 if stage == "成熟期" else 70
        )
    
    # ==================== 热度-实质背离检测 ====================
    
    def divergence_prediction(self, periods: int = 5) -> AdvancedPrediction:
        """
        热度-实质背离预测
        
        检测CPH(泡沫)与NQ(实质)的背离，预测修正
        """
        df = self.df
        
        # 计算背离度
        df["divergence"] = df["CPH"] - df["NQ"]
        df["divergence_ma"] = df["divergence"].rolling(5, min_periods=1).mean()
        
        current_div = df["divergence"].iloc[-1]
        div_trend = df["divergence"].diff(3).iloc[-1]
        
        # 判断背离类型
        if current_div > 20:
            divergence_type = "过热背离"
            correction_factor = -0.02 * (current_div - 20)
        elif current_div < -20:
            divergence_type = "低估背离"
            correction_factor = 0.02 * abs(current_div + 20)
        else:
            divergence_type = "正常范围"
            correction_factor = 0
        
        # 预测修正后的值
        base = df["total"].iloc[-1]
        trend = df["total"].diff(3).mean()
        
        forecasts = []
        for i in range(periods):
            # 背离会逐渐修正
            correction = correction_factor * (1 - 0.3 * i)
            pred = base + trend * (i + 1) + base * correction
            forecasts.append(pred)
        
        forecasts = np.array(forecasts)
        
        # 日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 置信区间（背离越大，不确定性越大）
        uncertainty = abs(current_div) / 50 + 1
        std = df["total"].std() * uncertainty
        upper = forecasts + 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.15)
        lower = forecasts - 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.15)
        
        insights = [
            f"🔍 背离类型: {divergence_type}",
            f"📊 当前背离度: {current_div:.2f}",
            f"📈 背离趋势: {'扩大' if div_trend > 0 else '收敛'}",
            f"⚠️ 预期修正幅度: {abs(correction_factor)*100:.1f}%"
        ]
        
        risk = min(100, max(0, abs(current_div) * 2))
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.65,
            method="divergence",
            signals={"type": divergence_type, "divergence": current_div},
            insights=insights,
            risk_score=risk
        )
    
    # ==================== 技术突破点预测 ====================
    
    def breakout_prediction(self, periods: int = 5) -> AdvancedPrediction:
        """
        技术突破点预测
        
        检测支撑位/阻力位突破，预测趋势延续
        """
        df = self.df
        
        # 计算支撑位和阻力位
        recent_20 = df["total"].tail(20)
        resistance = recent_20.max()
        support = recent_20.min()
        current = df["total"].iloc[-1]
        
        # 计算布林带
        ma20 = df["total"].rolling(20, min_periods=1).mean().iloc[-1]
        std20 = df["total"].rolling(20, min_periods=1).std().iloc[-1]
        bb_upper = ma20 + 2 * std20
        bb_lower = ma20 - 2 * std20
        
        # 判断突破
        if current > resistance * 0.98:
            signal = SignalType.STRONG_BUY
            breakout_type = "突破阻力位"
            trend_factor = 0.03
        elif current < support * 1.02:
            signal = SignalType.STRONG_SELL
            breakout_type = "跌破支撑位"
            trend_factor = -0.03
        elif current > bb_upper:
            signal = SignalType.SELL
            breakout_type = "触及布林上轨"
            trend_factor = -0.01
        elif current < bb_lower:
            signal = SignalType.BUY
            breakout_type = "触及布林下轨"
            trend_factor = 0.01
        else:
            signal = SignalType.HOLD
            breakout_type = "区间震荡"
            trend_factor = 0
        
        # 预测
        base = current
        forecasts = base * (1 + np.cumsum(np.full(periods, trend_factor) * np.power(0.8, np.arange(periods))))
        
        # 日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 置信区间
        std = df["total"].std()
        upper = forecasts + 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.12)
        lower = forecasts - 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.12)
        
        insights = [
            f"📊 当前位置: {current:.2f}",
            f"🔺 阻力位: {resistance:.2f}",
            f"🔻 支撑位: {support:.2f}",
            f"📈 突破状态: {breakout_type}",
            f"🎯 信号: {signal.value}"
        ]
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.6,
            method="breakout",
            signals={"signal": signal.value, "type": breakout_type, 
                    "support": support, "resistance": resistance},
            insights=insights,
            risk_score=40 if signal == SignalType.HOLD else 60
        )
    
    # ==================== 蒙特卡洛模拟 ====================
    
    def monte_carlo_prediction(self, periods: int = 5, 
                               simulations: int = 1000) -> AdvancedPrediction:
        """
        蒙特卡洛模拟预测
        
        通过大量随机模拟估计未来分布
        """
        df = self.df
        
        # 计算收益率分布参数
        returns = df["total"].pct_change().dropna()
        mu = returns.mean()
        sigma = returns.std()
        
        # 模拟
        current = df["total"].iloc[-1]
        all_paths = np.zeros((simulations, periods))
        
        for sim in range(simulations):
            path = [current]
            for t in range(periods):
                # 几何布朗运动
                drift = mu - 0.5 * sigma**2
                shock = sigma * np.random.normal()
                next_val = path[-1] * np.exp(drift + shock)
                path.append(next_val)
            all_paths[sim] = path[1:]
        
        # 统计结果
        forecasts = np.median(all_paths, axis=0)
        upper = np.percentile(all_paths, 97.5, axis=0)
        lower = np.percentile(all_paths, 2.5, axis=0)
        
        # 计算VaR
        final_returns = (all_paths[:, -1] - current) / current
        var_95 = np.percentile(final_returns, 5) * 100
        
        # 日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 计算上涨概率
        prob_up = np.mean(all_paths[:, -1] > current) * 100
        
        insights = [
            f"🎲 模拟次数: {simulations}",
            f"📈 预期收益率: {mu*100:.2f}%/期",
            f"📊 波动率: {sigma*100:.2f}%",
            f"⬆️ 上涨概率: {prob_up:.1f}%",
            f"⚠️ 95% VaR: {var_95:.2f}%"
        ]
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.95,
            method="monte_carlo",
            signals={"prob_up": prob_up, "var_95": var_95},
            insights=insights,
            risk_score=max(0, min(100, -var_95 * 2))
        )
    
    # ==================== 灰色预测 GM(1,1) ====================
    
    def grey_prediction(self, periods: int = 5) -> AdvancedPrediction:
        """
        灰色预测 GM(1,1)
        
        适用于小样本、贫信息的预测
        """
        df = self.df
        x0 = df["total"].values[-10:]  # 使用最近10个数据点
        n = len(x0)
        
        # 累加生成
        x1 = np.cumsum(x0)
        
        # 构建矩阵
        z1 = 0.5 * (x1[:-1] + x1[1:])
        B = np.column_stack([-z1, np.ones(n-1)])
        Y = x0[1:]
        
        # 最小二乘估计
        try:
            params = np.linalg.lstsq(B, Y, rcond=None)[0]
            a, b = params
        except:
            a, b = 0.1, x0.mean()
        
        # 预测
        def predict(k):
            return (x0[0] - b/a) * np.exp(-a * k) + b/a
        
        forecasts = []
        for k in range(n, n + periods):
            pred_cumsum = predict(k)
            prev_cumsum = predict(k-1) if k > 0 else x1[-1]
            pred_val = pred_cumsum - prev_cumsum
            forecasts.append(pred_val)
        
        forecasts = np.array(forecasts)
        
        # 日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 置信区间
        residuals = x0[1:] - np.diff(np.array([predict(k) for k in range(n)]))
        std_err = np.std(residuals) if len(residuals) > 0 else x0.std()
        upper = forecasts + 1.96 * std_err * np.sqrt(np.arange(1, periods + 1) * 0.3)
        lower = forecasts - 1.96 * std_err * np.sqrt(np.arange(1, periods + 1) * 0.3)
        
        # 发展系数判断
        if a < -0.3:
            trend = "快速增长"
        elif a < 0:
            trend = "缓慢增长"
        elif a < 0.3:
            trend = "缓慢衰减"
        else:
            trend = "快速衰减"
        
        insights = [
            f"📊 发展系数 a: {a:.4f}",
            f"📈 灰作用量 b: {b:.2f}",
            f"🎯 趋势判断: {trend}",
            f"📉 预测方法: GM(1,1)灰色模型"
        ]
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.7,
            method="grey_gm11",
            signals={"a": a, "b": b, "trend": trend},
            insights=insights,
            risk_score=50
        )
    
    # ==================== 马尔可夫链预测 ====================
    
    def markov_prediction(self, periods: int = 5, 
                          n_states: int = 3) -> AdvancedPrediction:
        """
        马尔可夫链预测
        
        基于状态转移概率预测
        """
        df = self.df
        returns = df["total"].pct_change().dropna()
        
        # 划分状态
        thresholds = np.percentile(returns, [33, 67])
        
        def to_state(r):
            if r < thresholds[0]:
                return 0  # 下跌
            elif r < thresholds[1]:
                return 1  # 平稳
            else:
                return 2  # 上涨
        
        states = [to_state(r) for r in returns]
        
        # 计算转移矩阵
        trans_matrix = np.zeros((n_states, n_states))
        for i in range(len(states) - 1):
            trans_matrix[states[i], states[i+1]] += 1
        
        # 归一化
        row_sums = trans_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        trans_matrix = trans_matrix / row_sums
        
        # 从当前状态预测
        current_state = states[-1] if states else 1
        state_values = {0: -0.02, 1: 0, 2: 0.02}  # 状态对应的收益率
        
        forecasts = []
        prob_dist = np.zeros(n_states)
        prob_dist[current_state] = 1.0
        
        base = df["total"].iloc[-1]
        
        for t in range(periods):
            prob_dist = prob_dist @ trans_matrix
            expected_return = sum(prob_dist[s] * state_values[s] for s in range(n_states))
            base = base * (1 + expected_return)
            forecasts.append(base)
        
        forecasts = np.array(forecasts)
        
        # 日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 置信区间
        std = df["total"].std()
        upper = forecasts + 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.2)
        lower = forecasts - 1.96 * std * np.sqrt(np.arange(1, periods + 1) * 0.2)
        
        state_names = {0: "下跌", 1: "平稳", 2: "上涨"}
        insights = [
            f"📊 当前状态: {state_names[current_state]}",
            f"🔄 转移到上涨概率: {trans_matrix[current_state, 2]*100:.1f}%",
            f"🔄 转移到平稳概率: {trans_matrix[current_state, 1]*100:.1f}%",
            f"🔄 转移到下跌概率: {trans_matrix[current_state, 0]*100:.1f}%"
        ]
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.65,
            method="markov",
            signals={"current_state": state_names[current_state], 
                    "trans_matrix": trans_matrix.tolist()},
            insights=insights,
            risk_score=60 if current_state == 0 else 30 if current_state == 2 else 45
        )
    
    # ==================== 多因子回归预测 ====================
    
    def multifactor_prediction(self, periods: int = 5) -> AdvancedPrediction:
        """
        多因子回归预测
        
        考虑多个影响因素
        """
        df = self.df
        
        # 准备特征
        features = ["NQ", "DJ", "CPH", "p"]
        X = df[features].values[:-1]
        y = df["total"].values[1:]
        
        # 简单线性回归
        X_with_intercept = np.column_stack([np.ones(len(X)), X])
        
        try:
            # 最小二乘
            coeffs = np.linalg.lstsq(X_with_intercept, y, rcond=None)[0]
        except:
            coeffs = np.zeros(len(features) + 1)
            coeffs[0] = df["total"].mean()
        
        # 预测
        last_features = df[features].iloc[-1].values
        base_pred = coeffs[0] + np.dot(last_features, coeffs[1:])
        
        # 趋势调整
        trend = df["total"].diff(3).mean()
        
        forecasts = []
        for i in range(periods):
            pred = base_pred + trend * (i + 1) * 0.5
            forecasts.append(pred)
        
        forecasts = np.array(forecasts)
        
        # 日期
        last_date = df["date"].iloc[-1]
        freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + freq, periods=periods, freq=freq)
        
        # 置信区间
        residuals = y - (coeffs[0] + X @ coeffs[1:])
        std_err = np.std(residuals)
        upper = forecasts + 1.96 * std_err
        lower = forecasts - 1.96 * std_err
        
        # 因子重要性
        factor_importance = {f: abs(c) for f, c in zip(features, coeffs[1:])}
        most_important = max(factor_importance, key=factor_importance.get)
        
        insights = [
            f"📊 最重要因子: {most_important}",
            f"📈 NQ系数: {coeffs[1]:.3f}",
            f"📈 DJ系数: {coeffs[2]:.3f}",
            f"📉 CPH系数: {coeffs[3]:.3f}",
            f"📰 论文数系数: {coeffs[4]:.3f}"
        ]
        
        return AdvancedPrediction(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=0.7,
            method="multifactor",
            signals={"coefficients": dict(zip(features, coeffs[1:])),
                    "most_important": most_important},
            insights=insights,
            risk_score=45
        )
    
    # ==================== 综合集成预测 ====================
    
    def ensemble_advanced_prediction(self, periods: int = 5) -> AdvancedPrediction:
        """
        综合集成预测
        
        整合多种方法，加权平均
        """
        methods = [
            ("lifecycle", self.lifecycle_prediction),
            ("divergence", self.divergence_prediction),
            ("breakout", self.breakout_prediction),
            ("monte_carlo", self.monte_carlo_prediction),
            ("grey", self.grey_prediction),
            ("markov", self.markov_prediction),
            ("multifactor", self.multifactor_prediction)
        ]
        
        predictions = {}
        weights = {}
        
        for name, method in methods:
            try:
                pred = method(periods)
                predictions[name] = pred
                # 基于置信度分配权重
                weights[name] = pred.confidence
            except Exception as e:
                print(f"{name} 预测失败: {e}")
        
        if not predictions:
            return self.monte_carlo_prediction(periods)
        
        # 归一化权重
        total_weight = sum(weights.values())
        weights = {k: v/total_weight for k, v in weights.items()}
        
        # 加权平均
        ensemble_forecast = np.zeros(periods)
        ensemble_upper = np.zeros(periods)
        ensemble_lower = np.zeros(periods)
        
        for name, pred in predictions.items():
            w = weights[name]
            ensemble_forecast += w * pred.values
            ensemble_upper += w * pred.upper_bound
            ensemble_lower += w * pred.lower_bound
        
        # 汇总信号
        risk_scores = [p.risk_score for p in predictions.values()]
        avg_risk = np.mean(risk_scores)
        
        all_insights = ["🔮 综合集成预测汇总:"]
        for name, pred in predictions.items():
            all_insights.append(f"  • {name}: {pred.insights[0] if pred.insights else ''}")
        
        # 获取日期
        dates = list(predictions.values())[0].dates
        
        return AdvancedPrediction(
            dates=dates,
            values=ensemble_forecast,
            upper_bound=ensemble_upper,
            lower_bound=ensemble_lower,
            confidence=0.8,
            method="ensemble_advanced",
            signals={"weights": weights, "individual_risks": 
                    {k: v.risk_score for k, v in predictions.items()}},
            insights=all_insights,
            risk_score=avg_risk
        )
    
    # ==================== 辅助方法 ====================
    
    def _infer_frequency(self) -> pd.DateOffset:
        """推断时间频率"""
        if len(self.df) < 2:
            return pd.DateOffset(years=1)
        
        diffs = self.df["date"].diff().dropna()
        median_diff = diffs.median().days
        
        if median_diff < 45:
            return pd.DateOffset(months=1)
        elif median_diff < 100:
            return pd.DateOffset(months=3)
        else:
            return pd.DateOffset(years=1)
    
    def generate_signals(self) -> Dict:
        """
        生成综合交易信号
        """
        df = self.df
        
        signals = {}
        
        # RSI信号
        delta = df["total"].diff()
        gain = delta.where(delta > 0, 0).rolling(14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=1).mean()
        rs = gain / (loss + EPS)
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]
        
        if current_rsi > 70:
            signals["RSI"] = ("超买", SignalType.SELL)
        elif current_rsi < 30:
            signals["RSI"] = ("超卖", SignalType.BUY)
        else:
            signals["RSI"] = ("中性", SignalType.HOLD)
        
        # 均线信号
        ma5 = df["total"].rolling(5, min_periods=1).mean().iloc[-1]
        ma20 = df["total"].rolling(20, min_periods=1).mean().iloc[-1]
        current = df["total"].iloc[-1]
        
        if current > ma5 > ma20:
            signals["均线"] = ("多头排列", SignalType.BUY)
        elif current < ma5 < ma20:
            signals["均线"] = ("空头排列", SignalType.SELL)
        else:
            signals["均线"] = ("震荡", SignalType.HOLD)
        
        # 背离信号
        div = df.get("CPH", pd.Series([50])).iloc[-1] - df.get("NQ", pd.Series([50])).iloc[-1]
        if div > 20:
            signals["背离"] = ("过热背离", SignalType.SELL)
        elif div < -20:
            signals["背离"] = ("低估背离", SignalType.BUY)
        else:
            signals["背离"] = ("正常", SignalType.HOLD)
        
        # 综合判断
        buy_count = sum(1 for _, (_, s) in signals.items() if s in [SignalType.BUY, SignalType.STRONG_BUY])
        sell_count = sum(1 for _, (_, s) in signals.items() if s in [SignalType.SELL, SignalType.STRONG_SELL])
        
        if buy_count > sell_count:
            signals["综合"] = ("看涨", SignalType.BUY)
        elif sell_count > buy_count:
            signals["综合"] = ("看跌", SignalType.SELL)
        else:
            signals["综合"] = ("观望", SignalType.HOLD)
        
        return signals
