"""
评估指标模块
计算预测模型的准确性评估指标
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import streamlit as st


class EvaluationMetrics:
    """预测模型评估指标计算器"""
    
    def __init__(self):
        self.metrics = {
            'MAE': self.mean_absolute_error,
            'RMSE': self.root_mean_square_error,
            'MAPE': self.mean_absolute_percentage_error,
            'MSE': self.mean_square_error,
            'R²': self.r_squared
        }
    
    def mean_absolute_error(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        计算平均绝对误差 (MAE)
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            float: MAE值
        """
        return np.mean(np.abs(actual - predicted))
    
    def root_mean_square_error(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        计算均方根误差 (RMSE)
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            float: RMSE值
        """
        return np.sqrt(np.mean((actual - predicted) ** 2))
    
    def mean_absolute_percentage_error(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        计算平均绝对百分比误差 (MAPE)
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            float: MAPE值 (百分比)
        """
        # 避免除零错误
        mask = actual != 0
        if not np.any(mask):
            return float('inf')
        
        return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    
    def mean_square_error(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        计算均方误差 (MSE)
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            float: MSE值
        """
        return np.mean((actual - predicted) ** 2)
    
    def r_squared(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        计算决定系数 (R²)
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            float: R²值
        """
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        
        return 1 - (ss_res / ss_tot)
    
    def calculate_all_metrics(self, actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
        """
        计算所有评估指标
        
        Args:
            actual: 实际值
            predicted: 预测值
            
        Returns:
            Dict[str, float]: 所有指标的字典
        """
        if len(actual) != len(predicted):
            raise ValueError("实际值和预测值的长度必须相同")
        
        if len(actual) == 0:
            return {name: 0.0 for name in self.metrics.keys()}
        
        results = {}
        for name, func in self.metrics.items():
            try:
                results[name] = func(actual, predicted)
            except Exception as e:
                st.warning(f"计算{name}时出错: {str(e)}")
                results[name] = float('nan')
        
        return results
    
    def evaluate_forecast_accuracy(self, historical_data: np.ndarray, 
                                 forecast_data: np.ndarray,
                                 test_size: int = None) -> Dict[str, float]:
        """
        评估预测准确性（使用历史数据的一部分作为测试集）
        
        Args:
            historical_data: 历史数据
            forecast_data: 预测数据
            test_size: 测试集大小，如果为None则使用预测数据长度
            
        Returns:
            Dict[str, float]: 评估指标
        """
        if test_size is None:
            test_size = len(forecast_data)
        
        if len(historical_data) < test_size:
            st.warning("历史数据不足以进行准确性评估")
            return {}
        
        # 使用历史数据的最后test_size个点作为测试集
        actual = historical_data[-test_size:]
        predicted = forecast_data[:test_size]
        
        return self.calculate_all_metrics(actual, predicted)
    
    def cross_validation_evaluation(self, data: np.ndarray, model_func, 
                                  params: Dict, n_splits: int = 5) -> Dict[str, List[float]]:
        """
        交叉验证评估
        
        Args:
            data: 时间序列数据
            model_func: 模型函数
            params: 模型参数
            n_splits: 交叉验证折数
            
        Returns:
            Dict[str, List[float]]: 每折的评估指标
        """
        if len(data) < n_splits * 2:
            st.warning("数据量不足以进行交叉验证")
            return {}
        
        fold_size = len(data) // n_splits
        results = {name: [] for name in self.metrics.keys()}
        
        for i in range(n_splits):
            # 分割数据
            start_idx = i * fold_size
            end_idx = start_idx + fold_size
            
            if end_idx >= len(data):
                break
            
            train_data = np.concatenate([data[:start_idx], data[end_idx:]])
            test_data = data[start_idx:end_idx]
            
            if len(train_data) == 0 or len(test_data) == 0:
                continue
            
            try:
                # 训练模型并预测
                forecast_params = params.copy()
                forecast_params['forecast_steps'] = len(test_data)
                predicted = model_func(train_data, forecast_params)
                
                if len(predicted) != len(test_data):
                    continue
                
                # 计算指标
                fold_metrics = self.calculate_all_metrics(test_data, predicted)
                for name, value in fold_metrics.items():
                    if not np.isnan(value):
                        results[name].append(value)
                        
            except Exception as e:
                st.warning(f"交叉验证第{i+1}折出错: {str(e)}")
                continue
        
        return results
    
    def format_metrics_display(self, metrics: Dict[str, float]) -> pd.DataFrame:
        """
        格式化指标显示
        
        Args:
            metrics: 指标字典
            
        Returns:
            pd.DataFrame: 格式化的指标表格
        """
        formatted_data = []
        
        metric_descriptions = {
            'MAE': '平均绝对误差',
            'RMSE': '均方根误差',
            'MAPE': '平均绝对百分比误差 (%)',
            'MSE': '均方误差',
            'R²': '决定系数'
        }
        
        for metric, value in metrics.items():
            description = metric_descriptions.get(metric, metric)
            
            if np.isnan(value) or np.isinf(value):
                formatted_value = "N/A"
            elif metric == 'MAPE':
                formatted_value = f"{value:.2f}%"
            elif metric == 'R²':
                formatted_value = f"{value:.4f}"
            else:
                formatted_value = f"{value:.4f}"
            
            formatted_data.append({
                '指标': metric,
                '描述': description,
                '数值': formatted_value
            })
        
        return pd.DataFrame(formatted_data)
    
    def compare_models(self, models_metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        比较多个模型的指标
        
        Args:
            models_metrics: 模型指标字典 {模型名: {指标名: 值}}
            
        Returns:
            pd.DataFrame: 模型比较表格
        """
        if not models_metrics:
            return pd.DataFrame()
        
        # 创建比较表格
        comparison_data = []
        metric_names = list(next(iter(models_metrics.values())).keys())
        
        for metric in metric_names:
            row = {'指标': metric}
            for model_name, metrics in models_metrics.items():
                value = metrics.get(metric, float('nan'))
                if np.isnan(value) or np.isinf(value):
                    row[model_name] = "N/A"
                elif metric == 'MAPE':
                    row[model_name] = f"{value:.2f}%"
                elif metric == 'R²':
                    row[model_name] = f"{value:.4f}"
                else:
                    row[model_name] = f"{value:.4f}"
            
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def get_best_model(self, models_metrics: Dict[str, Dict[str, float]], 
                      primary_metric: str = 'RMSE') -> str:
        """
        根据主要指标选择最佳模型
        
        Args:
            models_metrics: 模型指标字典
            primary_metric: 主要评估指标
            
        Returns:
            str: 最佳模型名称
        """
        if not models_metrics:
            return ""
        
        best_model = None
        best_value = float('inf') if primary_metric != 'R²' else float('-inf')
        
        for model_name, metrics in models_metrics.items():
            value = metrics.get(primary_metric, float('nan'))
            
            if np.isnan(value) or np.isinf(value):
                continue
            
            if primary_metric == 'R²':
                # R²越大越好
                if value > best_value:
                    best_value = value
                    best_model = model_name
            else:
                # 其他指标越小越好
                if value < best_value:
                    best_value = value
                    best_model = model_name
        
        return best_model or list(models_metrics.keys())[0]
