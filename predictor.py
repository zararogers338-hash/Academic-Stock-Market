# predictor.py
# 学术股市预测引擎 - Academic Stock Market Prediction Engine
"""
本模块实现多种预测算法：
1. 时间序列预测（ARIMA-like, 指数平滑）
2. 趋势外推预测
3. 机器学习预测（线性回归、随机森林等）
4. 综合集成预测
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

EPS = 1e-6


class PredictionMethod(Enum):
    """预测方法枚举"""
    EXPONENTIAL_SMOOTHING = "exponential_smoothing"
    LINEAR_TREND = "linear_trend"
    POLYNOMIAL_TREND = "polynomial_trend"
    MOVING_AVERAGE = "moving_average"
    WEIGHTED_ENSEMBLE = "weighted_ensemble"
    MOMENTUM_BASED = "momentum_based"
    ARIMA_LIKE = "arima_like"


@dataclass
class PredictionResult:
    """预测结果数据类"""
    dates: pd.DatetimeIndex  # 预测日期
    values: np.ndarray       # 预测值
    upper_bound: np.ndarray  # 置信上界
    lower_bound: np.ndarray  # 置信下界
    confidence: float        # 置信度 (0-1)
    method: str              # 使用的方法
    metrics: Dict            # 额外指标


class AcademicStockPredictor:
    """
    学术股市预测器
    
    基于历史学术指标数据预测未来趋势，支持多种预测方法和集成策略。
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        初始化预测器
        
        Args:
            df: 包含历史数据的DataFrame，必须包含 'date' 和各项指标列
        """
        self.df = df.copy().sort_values("date").reset_index(drop=True)
        self.history_length = len(df)
        
        # 预处理数据
        self._preprocess()
    
    def _preprocess(self):
        """数据预处理"""
        # 确保必要的列存在
        required_cols = ["date", "total", "NQ", "DJ", "CPH"]
        for col in required_cols:
            if col not in self.df.columns:
                if col == "total":
                    self.df["total"] = 50.0  # 默认值
                elif col in ["NQ", "DJ", "CPH"]:
                    self.df[col] = 50.0
        
        # 转换日期
        self.df["date"] = pd.to_datetime(self.df["date"])
        
        # 计算时间特征
        self.df["time_idx"] = np.arange(len(self.df))
        self.df["year"] = self.df["date"].dt.year
        self.df["month"] = self.df["date"].dt.month
        
    def _exponential_smoothing(self, series: np.ndarray, alpha: float = 0.3, 
                                beta: float = 0.1, periods: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        双指数平滑预测（Holt方法）
        
        Args:
            series: 历史数据序列
            alpha: 水平平滑系数
            beta: 趋势平滑系数
            periods: 预测期数
            
        Returns:
            预测值和标准误差
        """
        n = len(series)
        if n < 2:
            return np.full(periods, series[-1] if n > 0 else 50.0), np.full(periods, 5.0)
        
        # 初始化
        level = series[0]
        trend = series[1] - series[0] if n > 1 else 0
        
        # 拟合历史数据
        fitted = np.zeros(n)
        for i in range(n):
            if i == 0:
                fitted[i] = level
            else:
                old_level = level
                level = alpha * series[i] + (1 - alpha) * (level + trend)
                trend = beta * (level - old_level) + (1 - beta) * trend
                fitted[i] = level
        
        # 计算残差标准差
        residuals = series - fitted
        std_err = np.std(residuals) if len(residuals) > 1 else 5.0
        
        # 预测未来
        forecasts = np.zeros(periods)
        for h in range(periods):
            forecasts[h] = level + (h + 1) * trend
        
        # 预测误差随时间增长
        forecast_std = std_err * np.sqrt(1 + np.arange(1, periods + 1) * 0.1)
        
        return forecasts, forecast_std
    
    def _linear_trend(self, series: np.ndarray, periods: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        线性趋势外推
        
        Args:
            series: 历史数据序列
            periods: 预测期数
            
        Returns:
            预测值和标准误差
        """
        n = len(series)
        if n < 2:
            return np.full(periods, series[-1] if n > 0 else 50.0), np.full(periods, 5.0)
        
        x = np.arange(n)
        
        # 最小二乘拟合
        x_mean = np.mean(x)
        y_mean = np.mean(series)
        
        numerator = np.sum((x - x_mean) * (series - y_mean))
        denominator = np.sum((x - x_mean) ** 2) + EPS
        
        slope = numerator / denominator
        intercept = y_mean - slope * x_mean
        
        # 计算R²和残差标准差
        fitted = intercept + slope * x
        ss_res = np.sum((series - fitted) ** 2)
        ss_tot = np.sum((series - y_mean) ** 2) + EPS
        r_squared = 1 - ss_res / ss_tot
        
        std_err = np.sqrt(ss_res / (n - 2)) if n > 2 else 5.0
        
        # 预测未来
        future_x = np.arange(n, n + periods)
        forecasts = intercept + slope * future_x
        
        # 预测误差
        forecast_std = std_err * np.sqrt(1 + 1/n + (future_x - x_mean)**2 / denominator)
        
        return forecasts, forecast_std
    
    def _polynomial_trend(self, series: np.ndarray, degree: int = 2, 
                          periods: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        多项式趋势外推
        
        Args:
            series: 历史数据序列
            degree: 多项式阶数
            periods: 预测期数
            
        Returns:
            预测值和标准误差
        """
        n = len(series)
        if n < degree + 1:
            return self._linear_trend(series, periods)
        
        x = np.arange(n)
        
        # 多项式拟合
        coeffs = np.polyfit(x, series, degree)
        poly = np.poly1d(coeffs)
        
        # 计算残差
        fitted = poly(x)
        residuals = series - fitted
        std_err = np.std(residuals) if len(residuals) > 1 else 5.0
        
        # 预测未来
        future_x = np.arange(n, n + periods)
        forecasts = poly(future_x)
        
        # 多项式外推误差增长更快
        forecast_std = std_err * np.sqrt(1 + np.arange(1, periods + 1) * 0.2)
        
        return forecasts, forecast_std
    
    def _moving_average_forecast(self, series: np.ndarray, window: int = 5, 
                                  periods: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        移动平均预测
        
        Args:
            series: 历史数据序列
            window: 移动窗口大小
            periods: 预测期数
            
        Returns:
            预测值和标准误差
        """
        n = len(series)
        effective_window = min(window, n)
        
        if n == 0:
            return np.full(periods, 50.0), np.full(periods, 5.0)
        
        # 计算移动平均和趋势
        recent = series[-effective_window:]
        ma = np.mean(recent)
        
        if effective_window > 1:
            trend = (recent[-1] - recent[0]) / (effective_window - 1)
        else:
            trend = 0
        
        std_err = np.std(recent) if len(recent) > 1 else 5.0
        
        # 预测
        forecasts = ma + trend * np.arange(1, periods + 1)
        forecast_std = std_err * np.sqrt(1 + np.arange(1, periods + 1) * 0.1)
        
        return forecasts, forecast_std
    
    def _momentum_based_forecast(self, series: np.ndarray, 
                                  periods: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于动量的预测
        
        利用学术领域的动量效应（热门领域持续热门）
        
        Args:
            series: 历史数据序列
            periods: 预测期数
            
        Returns:
            预测值和标准误差
        """
        n = len(series)
        if n < 3:
            return self._moving_average_forecast(series, 3, periods)
        
        # 计算不同时间尺度的动量
        short_momentum = (series[-1] - series[-3]) / 2 if n >= 3 else 0
        
        if n >= 6:
            medium_momentum = (series[-1] - series[-6]) / 5
        else:
            medium_momentum = short_momentum
        
        if n >= 12:
            long_momentum = (series[-1] - series[-12]) / 11
        else:
            long_momentum = medium_momentum
        
        # 加权平均动量
        weighted_momentum = 0.5 * short_momentum + 0.3 * medium_momentum + 0.2 * long_momentum
        
        # 动量衰减因子（动量随时间减弱）
        decay = 0.9
        
        # 预测
        forecasts = np.zeros(periods)
        current = series[-1]
        momentum = weighted_momentum
        
        for h in range(periods):
            current = current + momentum
            momentum = momentum * decay
            forecasts[h] = current
        
        # 标准误差
        std_err = np.std(np.diff(series)) if n > 1 else 5.0
        forecast_std = std_err * np.sqrt(1 + np.arange(1, periods + 1) * 0.15)
        
        return forecasts, forecast_std
    
    def _arima_like_forecast(self, series: np.ndarray, 
                              periods: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        类ARIMA预测（简化版，不依赖statsmodels）
        
        结合自回归和移动平均的思想
        
        Args:
            series: 历史数据序列
            periods: 预测期数
            
        Returns:
            预测值和标准误差
        """
        n = len(series)
        if n < 5:
            return self._exponential_smoothing(series, periods=periods)
        
        # 差分序列（近似平稳化）
        diff = np.diff(series)
        
        # 自回归系数估计（使用最近几个滞后）
        p = min(3, n - 2)  # AR阶数
        
        # 简单的Yule-Walker估计
        if len(diff) > p:
            # 计算自相关
            autocorr = np.correlate(diff - np.mean(diff), diff - np.mean(diff), mode='full')
            autocorr = autocorr[len(autocorr)//2:] / (np.var(diff) * len(diff) + EPS)
            
            # AR系数
            ar_coeffs = autocorr[1:p+1] * 0.5  # 缩减以保持稳定性
        else:
            ar_coeffs = np.array([0.3, 0.2, 0.1])[:min(p, 3)]
        
        # 残差标准差
        std_err = np.std(diff) if len(diff) > 1 else 5.0
        
        # 预测
        extended = list(series)
        for h in range(periods):
            # AR预测（在差分上）
            pred_diff = 0
            for i, coef in enumerate(ar_coeffs):
                if len(extended) > i + 1:
                    pred_diff += coef * (extended[-1-i] - extended[-2-i])
            
            # 加入趋势
            recent_trend = np.mean(diff[-min(5, len(diff)):]) if len(diff) > 0 else 0
            pred_diff = 0.7 * pred_diff + 0.3 * recent_trend
            
            # 还原到原始尺度
            extended.append(extended[-1] + pred_diff)
        
        forecasts = np.array(extended[-periods:])
        forecast_std = std_err * np.sqrt(1 + np.arange(1, periods + 1) * 0.12)
        
        return forecasts, forecast_std
    
    def _ensemble_forecast(self, series: np.ndarray, periods: int = 5,
                           methods: List[str] = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        集成预测（加权组合多种方法）
        
        Args:
            series: 历史数据序列
            periods: 预测期数
            methods: 要使用的方法列表
            
        Returns:
            预测值、标准误差和各方法结果
        """
        if methods is None:
            methods = ["exponential_smoothing", "linear_trend", "momentum_based", "arima_like"]
        
        all_forecasts = {}
        all_stds = {}
        
        # 收集各方法预测
        for method in methods:
            if method == "exponential_smoothing":
                f, s = self._exponential_smoothing(series, periods=periods)
            elif method == "linear_trend":
                f, s = self._linear_trend(series, periods=periods)
            elif method == "polynomial_trend":
                f, s = self._polynomial_trend(series, periods=periods)
            elif method == "moving_average":
                f, s = self._moving_average_forecast(series, periods=periods)
            elif method == "momentum_based":
                f, s = self._momentum_based_forecast(series, periods=periods)
            elif method == "arima_like":
                f, s = self._arima_like_forecast(series, periods=periods)
            else:
                continue
            
            all_forecasts[method] = f
            all_stds[method] = s
        
        if not all_forecasts:
            return self._exponential_smoothing(series, periods=periods) + ({},)
        
        # 基于历史回测表现计算权重
        weights = self._calculate_ensemble_weights(series, all_forecasts.keys())
        
        # 加权平均
        ensemble_forecast = np.zeros(periods)
        ensemble_var = np.zeros(periods)
        
        for method in all_forecasts:
            w = weights.get(method, 1.0 / len(all_forecasts))
            ensemble_forecast += w * all_forecasts[method]
            ensemble_var += w * all_stds[method] ** 2
        
        ensemble_std = np.sqrt(ensemble_var)
        
        return ensemble_forecast, ensemble_std, {"individual": all_forecasts, "weights": weights}
    
    def _calculate_ensemble_weights(self, series: np.ndarray, 
                                    methods: List[str]) -> Dict[str, float]:
        """
        通过回测计算各方法的集成权重
        
        Args:
            series: 历史数据
            methods: 方法列表
            
        Returns:
            方法权重字典
        """
        n = len(series)
        if n < 10:
            # 数据太少，使用等权重
            return {m: 1.0 / len(methods) for m in methods}
        
        # 使用最后20%数据做验证
        split = int(n * 0.8)
        train = series[:split]
        valid = series[split:]
        valid_periods = len(valid)
        
        errors = {}
        
        for method in methods:
            if method == "exponential_smoothing":
                f, _ = self._exponential_smoothing(train, periods=valid_periods)
            elif method == "linear_trend":
                f, _ = self._linear_trend(train, periods=valid_periods)
            elif method == "polynomial_trend":
                f, _ = self._polynomial_trend(train, periods=valid_periods)
            elif method == "moving_average":
                f, _ = self._moving_average_forecast(train, periods=valid_periods)
            elif method == "momentum_based":
                f, _ = self._momentum_based_forecast(train, periods=valid_periods)
            elif method == "arima_like":
                f, _ = self._arima_like_forecast(train, periods=valid_periods)
            else:
                continue
            
            # 计算RMSE
            mse = np.mean((f - valid) ** 2)
            errors[method] = np.sqrt(mse) + EPS
        
        # 误差的倒数作为权重
        inv_errors = {m: 1.0 / e for m, e in errors.items()}
        total = sum(inv_errors.values())
        
        weights = {m: v / total for m, v in inv_errors.items()}
        
        return weights
    
    def predict(self, target: str = "total", periods: int = 5,
                method: str = "weighted_ensemble", 
                confidence_level: float = 0.95) -> PredictionResult:
        """
        执行预测
        
        Args:
            target: 预测目标列名 ("total", "NQ", "DJ", "CPH" 等)
            periods: 预测期数
            method: 预测方法
            confidence_level: 置信水平
            
        Returns:
            PredictionResult 预测结果对象
        """
        if target not in self.df.columns:
            raise ValueError(f"目标列 '{target}' 不存在")
        
        series = self.df[target].values
        
        # 根据方法执行预测
        if method == "weighted_ensemble":
            forecasts, std_err, extra = self._ensemble_forecast(series, periods)
        elif method == "exponential_smoothing":
            forecasts, std_err = self._exponential_smoothing(series, periods=periods)
            extra = {}
        elif method == "linear_trend":
            forecasts, std_err = self._linear_trend(series, periods=periods)
            extra = {}
        elif method == "polynomial_trend":
            forecasts, std_err = self._polynomial_trend(series, periods=periods)
            extra = {}
        elif method == "moving_average":
            forecasts, std_err = self._moving_average_forecast(series, periods=periods)
            extra = {}
        elif method == "momentum_based":
            forecasts, std_err = self._momentum_based_forecast(series, periods=periods)
            extra = {}
        elif method == "arima_like":
            forecasts, std_err = self._arima_like_forecast(series, periods=periods)
            extra = {}
        else:
            raise ValueError(f"未知预测方法: {method}")
        
        # 生成预测日期
        last_date = self.df["date"].iloc[-1]
        date_freq = self._infer_frequency()
        future_dates = pd.date_range(start=last_date + date_freq, periods=periods, freq=date_freq)
        
        # 计算置信区间
        z_score = 1.96 if confidence_level == 0.95 else 1.645 if confidence_level == 0.90 else 2.576
        upper = forecasts + z_score * std_err
        lower = forecasts - z_score * std_err
        
        # 计算置信度（基于历史波动性）
        cv = np.std(series) / (np.mean(series) + EPS)  # 变异系数
        base_confidence = max(0.5, min(0.95, 1 - cv))
        
        # 置信度随预测期衰减
        decay_factor = 0.95 ** np.arange(periods)
        confidence = base_confidence * np.mean(decay_factor)
        
        return PredictionResult(
            dates=future_dates,
            values=forecasts,
            upper_bound=upper,
            lower_bound=lower,
            confidence=confidence,
            method=method,
            metrics={
                "std_error": std_err.tolist(),
                "z_score": z_score,
                "history_length": len(series),
                "last_value": float(series[-1]),
                "extra": extra
            }
        )
    
    def _infer_frequency(self) -> pd.DateOffset:
        """推断时间序列频率"""
        if len(self.df) < 2:
            return pd.DateOffset(years=1)
        
        diffs = self.df["date"].diff().dropna()
        median_diff = diffs.median().days
        
        if median_diff < 45:
            return pd.DateOffset(months=1)
        elif median_diff < 100:
            return pd.DateOffset(months=3)
        elif median_diff < 200:
            return pd.DateOffset(months=6)
        else:
            return pd.DateOffset(years=1)
    
    def predict_all_indices(self, periods: int = 5, 
                            method: str = "weighted_ensemble") -> Dict[str, PredictionResult]:
        """
        预测所有主要指标
        
        Args:
            periods: 预测期数
            method: 预测方法
            
        Returns:
            各指标的预测结果字典
        """
        results = {}
        targets = ["total", "NQ", "DJ", "CPH", "AVI", "AMI", "AFGI"]
        
        for target in targets:
            if target in self.df.columns:
                try:
                    results[target] = self.predict(target, periods, method)
                except Exception as e:
                    print(f"预测 {target} 失败: {e}")
        
        return results
    
    def get_trend_analysis(self) -> Dict:
        """
        获取趋势分析报告
        
        Returns:
            趋势分析字典
        """
        analysis = {}
        
        for col in ["total", "NQ", "DJ", "CPH"]:
            if col not in self.df.columns:
                continue
            
            series = self.df[col].values
            n = len(series)
            
            if n < 2:
                analysis[col] = {"trend": "数据不足", "strength": 0}
                continue
            
            # 短期趋势（最近5期）
            short_n = min(5, n)
            short_change = (series[-1] - series[-short_n]) / (series[-short_n] + EPS)
            
            # 中期趋势（最近10期）
            mid_n = min(10, n)
            mid_change = (series[-1] - series[-mid_n]) / (series[-mid_n] + EPS)
            
            # 长期趋势（全部数据）
            long_change = (series[-1] - series[0]) / (series[0] + EPS)
            
            # 判断趋势方向
            if short_change > 0.05:
                short_trend = "上升"
            elif short_change < -0.05:
                short_trend = "下降"
            else:
                short_trend = "平稳"
            
            # 趋势强度
            strength = abs(short_change) * 100
            
            # 波动性
            volatility = np.std(series) / (np.mean(series) + EPS)
            
            analysis[col] = {
                "short_trend": short_trend,
                "short_change": f"{short_change*100:.2f}%",
                "mid_change": f"{mid_change*100:.2f}%",
                "long_change": f"{long_change*100:.2f}%",
                "strength": min(100, strength),
                "volatility": f"{volatility*100:.2f}%",
                "current_value": float(series[-1]),
                "mean": float(np.mean(series)),
                "std": float(np.std(series))
            }
        
        return analysis


def create_prediction_dataframe(original_df: pd.DataFrame, 
                                 predictions: Dict[str, PredictionResult]) -> pd.DataFrame:
    """
    将预测结果合并为DataFrame
    
    Args:
        original_df: 原始历史数据
        predictions: 预测结果字典
        
    Returns:
        包含历史和预测数据的DataFrame
    """
    if not predictions:
        return original_df.copy()
    
    # 获取预测日期
    first_pred = next(iter(predictions.values()))
    future_dates = first_pred.dates
    
    # 创建预测行
    pred_rows = []
    for i, date in enumerate(future_dates):
        row = {"date": date, "_is_prediction": True}
        for col, pred in predictions.items():
            row[col] = pred.values[i]
            row[f"{col}_upper"] = pred.upper_bound[i]
            row[f"{col}_lower"] = pred.lower_bound[i]
        pred_rows.append(row)
    
    # 合并
    pred_df = pd.DataFrame(pred_rows)
    
    original_copy = original_df.copy()
    original_copy["_is_prediction"] = False
    
    # 确保列对齐
    for col in pred_df.columns:
        if col not in original_copy.columns:
            original_copy[col] = np.nan
    
    combined = pd.concat([original_copy, pred_df], ignore_index=True)
    
    return combined


# 辅助函数：生成预测摘要报告
def generate_prediction_summary(predictions: Dict[str, PredictionResult], 
                                 trend_analysis: Dict) -> str:
    """
    生成预测摘要报告（中文）
    
    Args:
        predictions: 预测结果
        trend_analysis: 趋势分析
        
    Returns:
        摘要文本
    """
    lines = ["=" * 50]
    lines.append("📊 学术股市预测摘要报告")
    lines.append("=" * 50)
    lines.append("")
    
    # 趋势分析部分
    lines.append("【当前趋势分析】")
    for col, analysis in trend_analysis.items():
        if isinstance(analysis, dict) and "short_trend" in analysis:
            lines.append(f"  {col}:")
            lines.append(f"    - 短期趋势: {analysis['short_trend']} ({analysis['short_change']})")
            lines.append(f"    - 当前值: {analysis['current_value']:.2f}")
            lines.append(f"    - 波动性: {analysis['volatility']}")
    
    lines.append("")
    lines.append("【未来预测】")
    
    for col, pred in predictions.items():
        lines.append(f"  {col} 预测 (方法: {pred.method}):")
        lines.append(f"    - 置信度: {pred.confidence*100:.1f}%")
        for i, (date, val, upper, lower) in enumerate(zip(
            pred.dates, pred.values, pred.upper_bound, pred.lower_bound)):
            date_str = date.strftime("%Y-%m")
            lines.append(f"    - {date_str}: {val:.2f} (区间: {lower:.2f} ~ {upper:.2f})")
    
    lines.append("")
    lines.append("=" * 50)
    lines.append("⚠️ 注意：预测仅供参考，实际学术发展受多种因素影响")
    lines.append("=" * 50)
    
    return "\n".join(lines)
