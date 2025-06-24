"""
数据处理模块
负责数据加载、预处理和验证功能
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
import streamlit as st
from datetime import datetime


class DataProcessor:
    """时间序列数据处理器"""
    
    def __init__(self):
        self.data = None
        self.time_column = None
        self.value_column = None
        
    def load_data_from_upload(self, uploaded_file) -> bool:
        """
        从上传的文件加载数据
        
        Args:
            uploaded_file: Streamlit上传的文件对象
            
        Returns:
            bool: 加载是否成功
        """
        try:
            if uploaded_file.name.endswith('.csv'):
                self.data = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                self.data = pd.read_excel(uploaded_file)
            else:
                st.error("不支持的文件格式。请上传CSV或Excel文件。")
                return False
                
            return True
        except Exception as e:
            st.error(f"文件加载失败: {str(e)}")
            return False
    
    def validate_time_series_data(self) -> bool:
        """
        验证时间序列数据的有效性
        
        Returns:
            bool: 数据是否有效
        """
        if self.data is None:
            st.error("请先上传数据文件")
            return False
            
        if len(self.data) < 2:
            st.error("数据点太少，至少需要2个数据点")
            return False
            
        return True
    
    def detect_columns(self) -> Tuple[List[str], List[str]]:
        """
        自动检测可能的时间列和数值列
        
        Returns:
            Tuple[List[str], List[str]]: (时间列候选, 数值列候选)
        """
        if self.data is None:
            return [], []
            
        time_candidates = []
        value_candidates = []
        
        for col in self.data.columns:
            # 检测时间列
            if any(keyword in col.lower() for keyword in ['time', 'date', '时间', '日期']):
                time_candidates.append(col)
            elif self.data[col].dtype == 'object':
                # 尝试解析为日期
                try:
                    pd.to_datetime(self.data[col].head())
                    time_candidates.append(col)
                except:
                    pass
            
            # 检测数值列
            if pd.api.types.is_numeric_dtype(self.data[col]):
                value_candidates.append(col)
                
        return time_candidates, value_candidates
    
    def set_columns(self, time_col: str, value_col: str) -> bool:
        """
        设置时间列和数值列
        
        Args:
            time_col: 时间列名
            value_col: 数值列名
            
        Returns:
            bool: 设置是否成功
        """
        try:
            self.time_column = time_col
            self.value_column = value_col
            
            # 转换时间列
            if time_col:
                self.data[time_col] = pd.to_datetime(self.data[time_col])
                self.data = self.data.sort_values(time_col)
            
            # 验证数值列
            if not pd.api.types.is_numeric_dtype(self.data[value_col]):
                self.data[value_col] = pd.to_numeric(self.data[value_col], errors='coerce')
            
            # 删除缺失值
            self.data = self.data.dropna(subset=[value_col])
            
            return True
        except Exception as e:
            st.error(f"列设置失败: {str(e)}")
            return False
    
    def get_time_series(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取时间序列数据
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: (时间数组, 数值数组)
        """
        if self.data is None or self.value_column is None:
            return np.array([]), np.array([])
            
        values = self.data[self.value_column].values
        
        if self.time_column:
            times = self.data[self.time_column].values
        else:
            times = np.arange(len(values))
            
        return times, values
    
    def get_data_range(self, start_idx: int, end_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取指定范围的数据
        
        Args:
            start_idx: 开始索引
            end_idx: 结束索引
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (时间数组, 数值数组)
        """
        times, values = self.get_time_series()
        
        if len(values) == 0:
            return np.array([]), np.array([])
            
        start_idx = max(0, start_idx)
        end_idx = min(len(values), end_idx)
        
        return times[start_idx:end_idx], values[start_idx:end_idx]
    
    def get_data_info(self) -> dict:
        """
        获取数据基本信息
        
        Returns:
            dict: 数据信息
        """
        if self.data is None:
            return {}
            
        times, values = self.get_time_series()
        
        info = {
            'total_points': len(values),
            'time_range': None,
            'value_range': (np.min(values), np.max(values)) if len(values) > 0 else (0, 0),
            'missing_values': self.data[self.value_column].isna().sum() if self.value_column else 0,
            'columns': list(self.data.columns)
        }
        
        if self.time_column and len(times) > 0:
            info['time_range'] = (times[0], times[-1])
            
        return info
    
    def create_sample_data(self) -> pd.DataFrame:
        """
        创建示例数据
        
        Returns:
            pd.DataFrame: 示例时间序列数据
        """
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        trend = np.linspace(100, 200, 100)
        seasonal = 10 * np.sin(2 * np.pi * np.arange(100) / 30)
        noise = np.random.normal(0, 5, 100)
        values = trend + seasonal + noise
        
        return pd.DataFrame({
            '日期': dates,
            '销售额': values
        })
