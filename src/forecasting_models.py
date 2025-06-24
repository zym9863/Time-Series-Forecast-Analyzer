"""
预测算法模块
实现各种时间序列预测算法
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from typing import Tuple, Dict, Any
import streamlit as st


class ForecastingModels:
    """时间序列预测模型集合"""
    
    def __init__(self):
        self.models = {
            '移动平均': self.moving_average,
            '指数平滑': self.exponential_smoothing,
            '线性回归': self.linear_regression,
            '多项式回归': self.polynomial_regression
        }
    
    def get_available_models(self) -> list:
        """获取可用的预测模型列表"""
        return list(self.models.keys())
    
    def moving_average(self, data: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """
        移动平均预测
        
        Args:
            data: 历史数据
            params: 参数字典，包含 'window_size' 和 'forecast_steps'
            
        Returns:
            np.ndarray: 预测值
        """
        window_size = params.get('window_size', 5)
        forecast_steps = params.get('forecast_steps', 10)
        
        if len(data) < window_size:
            st.warning(f"数据点数量({len(data)})少于窗口大小({window_size})")
            window_size = len(data)
        
        # 计算移动平均
        forecasts = []
        for i in range(forecast_steps):
            if i == 0:
                # 第一个预测值使用最后window_size个数据点的平均值
                forecast = np.mean(data[-window_size:])
            else:
                # 后续预测值使用包含前面预测值的窗口
                recent_data = np.concatenate([data[-(window_size-i):], np.array(forecasts)])
                forecast = np.mean(recent_data[-window_size:])
            
            forecasts.append(forecast)
        
        return np.array(forecasts)
    
    def exponential_smoothing(self, data: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """
        指数平滑预测
        
        Args:
            data: 历史数据
            params: 参数字典，包含 'alpha' 和 'forecast_steps'
            
        Returns:
            np.ndarray: 预测值
        """
        alpha = params.get('alpha', 0.3)
        forecast_steps = params.get('forecast_steps', 10)
        
        if len(data) == 0:
            return np.array([])
        
        # 计算指数平滑
        smoothed = [data[0]]
        for i in range(1, len(data)):
            smoothed.append(alpha * data[i] + (1 - alpha) * smoothed[i-1])
        
        # 预测未来值
        last_smoothed = smoothed[-1]
        forecasts = [last_smoothed] * forecast_steps
        
        return np.array(forecasts)
    
    def linear_regression(self, data: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """
        线性回归预测
        
        Args:
            data: 历史数据
            params: 参数字典，包含 'forecast_steps'
            
        Returns:
            np.ndarray: 预测值
        """
        forecast_steps = params.get('forecast_steps', 10)
        
        if len(data) < 2:
            return np.array([data[-1]] * forecast_steps if len(data) > 0 else [0] * forecast_steps)
        
        # 准备数据
        X = np.arange(len(data)).reshape(-1, 1)
        y = data
        
        # 训练线性回归模型
        model = LinearRegression()
        model.fit(X, y)
        
        # 预测未来值
        future_X = np.arange(len(data), len(data) + forecast_steps).reshape(-1, 1)
        forecasts = model.predict(future_X)
        
        return forecasts
    
    def polynomial_regression(self, data: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """
        多项式回归预测
        
        Args:
            data: 历史数据
            params: 参数字典，包含 'degree' 和 'forecast_steps'
            
        Returns:
            np.ndarray: 预测值
        """
        degree = params.get('degree', 2)
        forecast_steps = params.get('forecast_steps', 10)
        
        if len(data) < degree + 1:
            # 如果数据点不足，降级为线性回归
            return self.linear_regression(data, params)
        
        # 准备数据
        X = np.arange(len(data)).reshape(-1, 1)
        y = data
        
        # 创建多项式特征
        poly_features = PolynomialFeatures(degree=degree)
        X_poly = poly_features.fit_transform(X)
        
        # 训练多项式回归模型
        model = LinearRegression()
        model.fit(X_poly, y)
        
        # 预测未来值
        future_X = np.arange(len(data), len(data) + forecast_steps).reshape(-1, 1)
        future_X_poly = poly_features.transform(future_X)
        forecasts = model.predict(future_X_poly)
        
        return forecasts
    
    def forecast(self, model_name: str, data: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """
        执行预测
        
        Args:
            model_name: 模型名称
            data: 历史数据
            params: 模型参数
            
        Returns:
            np.ndarray: 预测结果
        """
        if model_name not in self.models:
            raise ValueError(f"未知的模型: {model_name}")
        
        try:
            return self.models[model_name](data, params)
        except Exception as e:
            st.error(f"预测失败: {str(e)}")
            return np.array([])
    
    def get_model_parameters(self, model_name: str) -> Dict[str, Dict[str, Any]]:
        """
        获取模型参数配置
        
        Args:
            model_name: 模型名称
            
        Returns:
            Dict[str, Dict[str, Any]]: 参数配置
        """
        param_configs = {
            '移动平均': {
                'window_size': {
                    'type': 'slider',
                    'min_value': 2,
                    'max_value': 50,
                    'value': 5,
                    'step': 1,
                    'help': '移动平均的窗口大小'
                }
            },
            '指数平滑': {
                'alpha': {
                    'type': 'slider',
                    'min_value': 0.01,
                    'max_value': 1.0,
                    'value': 0.3,
                    'step': 0.01,
                    'help': '平滑系数，值越大对最新数据越敏感'
                }
            },
            '线性回归': {},
            '多项式回归': {
                'degree': {
                    'type': 'slider',
                    'min_value': 2,
                    'max_value': 6,
                    'value': 2,
                    'step': 1,
                    'help': '多项式的度数'
                }
            }
        }
        
        return param_configs.get(model_name, {})
    
    def validate_parameters(self, model_name: str, params: Dict[str, Any], data_length: int) -> bool:
        """
        验证模型参数
        
        Args:
            model_name: 模型名称
            params: 参数字典
            data_length: 数据长度
            
        Returns:
            bool: 参数是否有效
        """
        if model_name == '移动平均':
            window_size = params.get('window_size', 5)
            if window_size > data_length:
                st.warning(f"窗口大小({window_size})大于数据长度({data_length})")
                return False
        
        elif model_name == '多项式回归':
            degree = params.get('degree', 2)
            if degree >= data_length:
                st.warning(f"多项式度数({degree})应小于数据长度({data_length})")
                return False
        
        return True
