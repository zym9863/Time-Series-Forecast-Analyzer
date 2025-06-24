"""
数据处理模块测试
"""

import unittest
import pandas as pd
import numpy as np
import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_processor import DataProcessor


class TestDataProcessor(unittest.TestCase):
    """数据处理器测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.processor = DataProcessor()
        
        # 创建测试数据
        self.test_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=10, freq='D'),
            'value': [10, 12, 11, 15, 14, 16, 18, 17, 19, 20],
            'other': ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']
        })
        
        self.processor.data = self.test_data
    
    def test_detect_columns(self):
        """测试列检测功能"""
        time_candidates, value_candidates = self.processor.detect_columns()
        
        self.assertIn('date', time_candidates)
        self.assertIn('value', value_candidates)
        self.assertNotIn('other', value_candidates)
    
    def test_set_columns(self):
        """测试列设置功能"""
        result = self.processor.set_columns('date', 'value')
        self.assertTrue(result)
        self.assertEqual(self.processor.time_column, 'date')
        self.assertEqual(self.processor.value_column, 'value')
    
    def test_get_time_series(self):
        """测试时间序列获取"""
        self.processor.set_columns('date', 'value')
        times, values = self.processor.get_time_series()
        
        self.assertEqual(len(times), 10)
        self.assertEqual(len(values), 10)
        self.assertEqual(values[0], 10)
        self.assertEqual(values[-1], 20)
    
    def test_get_data_range(self):
        """测试数据范围获取"""
        self.processor.set_columns('date', 'value')
        times, values = self.processor.get_data_range(2, 5)
        
        self.assertEqual(len(times), 3)
        self.assertEqual(len(values), 3)
        self.assertEqual(values[0], 11)
        self.assertEqual(values[-1], 14)
    
    def test_validate_time_series_data(self):
        """测试数据验证"""
        # 有效数据
        result = self.processor.validate_time_series_data()
        self.assertTrue(result)
        
        # 无数据
        self.processor.data = None
        result = self.processor.validate_time_series_data()
        self.assertFalse(result)
        
        # 数据点太少
        self.processor.data = pd.DataFrame({'value': [1]})
        result = self.processor.validate_time_series_data()
        self.assertFalse(result)
    
    def test_get_data_info(self):
        """测试数据信息获取"""
        self.processor.set_columns('date', 'value')
        info = self.processor.get_data_info()
        
        self.assertEqual(info['total_points'], 10)
        self.assertEqual(info['value_range'], (10, 20))
        self.assertEqual(len(info['columns']), 3)
    
    def test_create_sample_data(self):
        """测试示例数据创建"""
        sample_data = self.processor.create_sample_data()
        
        self.assertIsInstance(sample_data, pd.DataFrame)
        self.assertEqual(len(sample_data), 100)
        self.assertIn('日期', sample_data.columns)
        self.assertIn('销售额', sample_data.columns)


if __name__ == '__main__':
    unittest.main()
