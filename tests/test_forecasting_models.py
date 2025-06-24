"""
预测模型测试
"""

import unittest
import numpy as np
import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from forecasting_models import ForecastingModels


class TestForecastingModels(unittest.TestCase):
    """预测模型测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.models = ForecastingModels()
        self.test_data = np.array([10, 12, 11, 15, 14, 16, 18, 17, 19, 20])
    
    def test_get_available_models(self):
        """测试获取可用模型"""
        available_models = self.models.get_available_models()
        
        self.assertIn('移动平均', available_models)
        self.assertIn('指数平滑', available_models)
        self.assertIn('线性回归', available_models)
        self.assertIn('多项式回归', available_models)
    
    def test_moving_average(self):
        """测试移动平均"""
        params = {'window_size': 3, 'forecast_steps': 5}
        result = self.models.moving_average(self.test_data, params)
        
        self.assertEqual(len(result), 5)
        self.assertIsInstance(result, np.ndarray)
        
        # 测试窗口大小大于数据长度的情况
        params = {'window_size': 20, 'forecast_steps': 3}
        result = self.models.moving_average(self.test_data, params)
        self.assertEqual(len(result), 3)
    
    def test_exponential_smoothing(self):
        """测试指数平滑"""
        params = {'alpha': 0.3, 'forecast_steps': 5}
        result = self.models.exponential_smoothing(self.test_data, params)
        
        self.assertEqual(len(result), 5)
        self.assertIsInstance(result, np.ndarray)
        
        # 测试空数据
        result = self.models.exponential_smoothing(np.array([]), params)
        self.assertEqual(len(result), 0)
    
    def test_linear_regression(self):
        """测试线性回归"""
        params = {'forecast_steps': 5}
        result = self.models.linear_regression(self.test_data, params)
        
        self.assertEqual(len(result), 5)
        self.assertIsInstance(result, np.ndarray)
        
        # 测试数据点不足的情况
        short_data = np.array([10])
        result = self.models.linear_regression(short_data, params)
        self.assertEqual(len(result), 5)
    
    def test_polynomial_regression(self):
        """测试多项式回归"""
        params = {'degree': 2, 'forecast_steps': 5}
        result = self.models.polynomial_regression(self.test_data, params)
        
        self.assertEqual(len(result), 5)
        self.assertIsInstance(result, np.ndarray)
        
        # 测试数据点不足的情况
        short_data = np.array([10, 12])
        result = self.models.polynomial_regression(short_data, params)
        self.assertEqual(len(result), 5)
    
    def test_forecast(self):
        """测试预测接口"""
        params = {'window_size': 3, 'forecast_steps': 5}
        result = self.models.forecast('移动平均', self.test_data, params)
        
        self.assertEqual(len(result), 5)
        self.assertIsInstance(result, np.ndarray)
        
        # 测试未知模型
        with self.assertRaises(ValueError):
            self.models.forecast('未知模型', self.test_data, params)
    
    def test_get_model_parameters(self):
        """测试获取模型参数配置"""
        # 移动平均参数
        params = self.models.get_model_parameters('移动平均')
        self.assertIn('window_size', params)
        
        # 指数平滑参数
        params = self.models.get_model_parameters('指数平滑')
        self.assertIn('alpha', params)
        
        # 线性回归参数（无特殊参数）
        params = self.models.get_model_parameters('线性回归')
        self.assertEqual(len(params), 0)
        
        # 多项式回归参数
        params = self.models.get_model_parameters('多项式回归')
        self.assertIn('degree', params)
    
    def test_validate_parameters(self):
        """测试参数验证"""
        # 有效参数
        params = {'window_size': 3}
        result = self.models.validate_parameters('移动平均', params, 10)
        self.assertTrue(result)
        
        # 窗口大小过大
        params = {'window_size': 15}
        result = self.models.validate_parameters('移动平均', params, 10)
        self.assertFalse(result)
        
        # 多项式度数过大
        params = {'degree': 15}
        result = self.models.validate_parameters('多项式回归', params, 10)
        self.assertFalse(result)


if __name__ == '__main__':
    unittest.main()
