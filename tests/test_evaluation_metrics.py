"""
评估指标测试
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluation_metrics import EvaluationMetrics


class TestEvaluationMetrics(unittest.TestCase):
    """评估指标测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.evaluator = EvaluationMetrics()
        self.actual = np.array([10, 12, 11, 15, 14])
        self.predicted = np.array([9, 13, 10, 16, 13])
    
    def test_mean_absolute_error(self):
        """测试平均绝对误差"""
        mae = self.evaluator.mean_absolute_error(self.actual, self.predicted)
        expected_mae = np.mean(np.abs(self.actual - self.predicted))
        self.assertAlmostEqual(mae, expected_mae, places=6)
    
    def test_root_mean_square_error(self):
        """测试均方根误差"""
        rmse = self.evaluator.root_mean_square_error(self.actual, self.predicted)
        expected_rmse = np.sqrt(np.mean((self.actual - self.predicted) ** 2))
        self.assertAlmostEqual(rmse, expected_rmse, places=6)
    
    def test_mean_absolute_percentage_error(self):
        """测试平均绝对百分比误差"""
        mape = self.evaluator.mean_absolute_percentage_error(self.actual, self.predicted)
        expected_mape = np.mean(np.abs((self.actual - self.predicted) / self.actual)) * 100
        self.assertAlmostEqual(mape, expected_mape, places=6)
        
        # 测试包含零值的情况
        actual_with_zero = np.array([0, 12, 11, 15, 14])
        predicted_with_zero = np.array([1, 13, 10, 16, 13])
        mape = self.evaluator.mean_absolute_percentage_error(actual_with_zero, predicted_with_zero)
        self.assertIsInstance(mape, float)
    
    def test_mean_square_error(self):
        """测试均方误差"""
        mse = self.evaluator.mean_square_error(self.actual, self.predicted)
        expected_mse = np.mean((self.actual - self.predicted) ** 2)
        self.assertAlmostEqual(mse, expected_mse, places=6)
    
    def test_r_squared(self):
        """测试决定系数"""
        r2 = self.evaluator.r_squared(self.actual, self.predicted)
        
        ss_res = np.sum((self.actual - self.predicted) ** 2)
        ss_tot = np.sum((self.actual - np.mean(self.actual)) ** 2)
        expected_r2 = 1 - (ss_res / ss_tot)
        
        self.assertAlmostEqual(r2, expected_r2, places=6)
        
        # 测试完美预测的情况
        perfect_predicted = self.actual.copy()
        r2_perfect = self.evaluator.r_squared(self.actual, perfect_predicted)
        self.assertAlmostEqual(r2_perfect, 1.0, places=6)
    
    def test_calculate_all_metrics(self):
        """测试计算所有指标"""
        metrics = self.evaluator.calculate_all_metrics(self.actual, self.predicted)
        
        self.assertIn('MAE', metrics)
        self.assertIn('RMSE', metrics)
        self.assertIn('MAPE', metrics)
        self.assertIn('MSE', metrics)
        self.assertIn('R²', metrics)
        
        # 验证指标值的合理性
        self.assertGreaterEqual(metrics['MAE'], 0)
        self.assertGreaterEqual(metrics['RMSE'], 0)
        self.assertGreaterEqual(metrics['MAPE'], 0)
        self.assertGreaterEqual(metrics['MSE'], 0)
        
        # 测试长度不匹配的情况
        with self.assertRaises(ValueError):
            self.evaluator.calculate_all_metrics(self.actual, self.predicted[:-1])
    
    def test_format_metrics_display(self):
        """测试指标格式化显示"""
        metrics = self.evaluator.calculate_all_metrics(self.actual, self.predicted)
        df = self.evaluator.format_metrics_display(metrics)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), len(metrics))
        self.assertIn('指标', df.columns)
        self.assertIn('描述', df.columns)
        self.assertIn('数值', df.columns)
    
    def test_compare_models(self):
        """测试模型比较"""
        models_metrics = {
            '模型A': {'MAE': 1.0, 'RMSE': 1.5, 'MAPE': 10.0},
            '模型B': {'MAE': 1.2, 'RMSE': 1.3, 'MAPE': 12.0}
        }
        
        df = self.evaluator.compare_models(models_metrics)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 3)  # 3个指标
        self.assertIn('指标', df.columns)
        self.assertIn('模型A', df.columns)
        self.assertIn('模型B', df.columns)
    
    def test_get_best_model(self):
        """测试最佳模型选择"""
        models_metrics = {
            '模型A': {'MAE': 1.0, 'RMSE': 1.5, 'R²': 0.8},
            '模型B': {'MAE': 1.2, 'RMSE': 1.3, 'R²': 0.9}
        }
        
        # 基于RMSE选择（越小越好）
        best_model = self.evaluator.get_best_model(models_metrics, 'RMSE')
        self.assertEqual(best_model, '模型B')
        
        # 基于R²选择（越大越好）
        best_model = self.evaluator.get_best_model(models_metrics, 'R²')
        self.assertEqual(best_model, '模型B')
        
        # 基于MAE选择（越小越好）
        best_model = self.evaluator.get_best_model(models_metrics, 'MAE')
        self.assertEqual(best_model, '模型A')


if __name__ == '__main__':
    unittest.main()
