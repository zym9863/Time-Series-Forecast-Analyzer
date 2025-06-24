"""
可视化模块
使用plotly实现交互式图表
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import streamlit as st
from typing import Tuple, Optional, List


class TimeSeriesVisualizer:
    """时间序列可视化器"""
    
    def __init__(self):
        self.colors = {
            'original': '#1f77b4',
            'forecast': '#ff7f0e',
            'selected': '#2ca02c',
            'background': '#f8f9fa'
        }
    
    def plot_original_data(self, times: np.ndarray, values: np.ndarray, 
                          title: str = "原始时间序列数据") -> go.Figure:
        """
        绘制原始时间序列数据
        
        Args:
            times: 时间数组
            values: 数值数组
            title: 图表标题
            
        Returns:
            go.Figure: plotly图表对象
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=times,
            y=values,
            mode='lines+markers',
            name='原始数据',
            line=dict(color=self.colors['original'], width=2),
            marker=dict(size=4),
            hovertemplate='<b>时间</b>: %{x}<br><b>数值</b>: %{y:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='时间',
            yaxis_title='数值',
            hovermode='x unified',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def plot_data_with_selection(self, times: np.ndarray, values: np.ndarray,
                               start_idx: int, end_idx: int,
                               title: str = "数据选择") -> go.Figure:
        """
        绘制带有选择范围的数据
        
        Args:
            times: 时间数组
            values: 数值数组
            start_idx: 选择开始索引
            end_idx: 选择结束索引
            title: 图表标题
            
        Returns:
            go.Figure: plotly图表对象
        """
        fig = go.Figure()
        
        # 全部数据（灰色）
        fig.add_trace(go.Scatter(
            x=times,
            y=values,
            mode='lines+markers',
            name='全部数据',
            line=dict(color='lightgray', width=1),
            marker=dict(size=3, color='lightgray'),
            hovertemplate='<b>时间</b>: %{x}<br><b>数值</b>: %{y:.2f}<extra></extra>'
        ))
        
        # 选中的数据（高亮）
        if start_idx < end_idx and end_idx <= len(values):
            selected_times = times[start_idx:end_idx]
            selected_values = values[start_idx:end_idx]
            
            fig.add_trace(go.Scatter(
                x=selected_times,
                y=selected_values,
                mode='lines+markers',
                name='选中数据',
                line=dict(color=self.colors['selected'], width=3),
                marker=dict(size=5),
                hovertemplate='<b>时间</b>: %{x}<br><b>数值</b>: %{y:.2f}<extra></extra>'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='时间',
            yaxis_title='数值',
            hovermode='x unified',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def plot_forecast_comparison(self, historical_times: np.ndarray, 
                               historical_values: np.ndarray,
                               forecast_times: np.ndarray,
                               forecast_values: np.ndarray,
                               model_name: str = "预测模型") -> go.Figure:
        """
        绘制预测结果对比图
        
        Args:
            historical_times: 历史时间数组
            historical_values: 历史数值数组
            forecast_times: 预测时间数组
            forecast_values: 预测数值数组
            model_name: 模型名称
            
        Returns:
            go.Figure: plotly图表对象
        """
        fig = go.Figure()
        
        # 历史数据
        fig.add_trace(go.Scatter(
            x=historical_times,
            y=historical_values,
            mode='lines+markers',
            name='历史数据',
            line=dict(color=self.colors['original'], width=2),
            marker=dict(size=4),
            hovertemplate='<b>时间</b>: %{x}<br><b>数值</b>: %{y:.2f}<extra></extra>'
        ))
        
        # 预测数据
        fig.add_trace(go.Scatter(
            x=forecast_times,
            y=forecast_values,
            mode='lines+markers',
            name=f'{model_name}预测',
            line=dict(color=self.colors['forecast'], width=2, dash='dash'),
            marker=dict(size=4, symbol='diamond'),
            hovertemplate='<b>时间</b>: %{x}<br><b>预测值</b>: %{y:.2f}<extra></extra>'
        ))
        
        # 添加分界线
        if len(historical_times) > 0 and len(forecast_times) > 0:
            boundary_x = historical_times[-1]
            y_range = [
                min(np.min(historical_values), np.min(forecast_values)),
                max(np.max(historical_values), np.max(forecast_values))
            ]

            # 处理日期时间类型的边界线
            try:
                fig.add_vline(
                    x=boundary_x,
                    line_dash="dot",
                    line_color="gray",
                    annotation_text="预测起点",
                    annotation_position="top"
                )
            except Exception:
                # 如果添加垂直线失败，添加一个形状代替
                fig.add_shape(
                    type="line",
                    x0=boundary_x, x1=boundary_x,
                    y0=y_range[0], y1=y_range[1],
                    line=dict(color="gray", dash="dot"),
                )
        
        fig.update_layout(
            title=f'{model_name} - 预测结果对比',
            xaxis_title='时间',
            yaxis_title='数值',
            hovermode='x unified',
            template='plotly_white',
            height=600,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig
    
    def plot_multiple_forecasts(self, historical_times: np.ndarray,
                              historical_values: np.ndarray,
                              forecasts: dict,
                              forecast_times: np.ndarray) -> go.Figure:
        """
        绘制多个模型的预测结果对比
        
        Args:
            historical_times: 历史时间数组
            historical_values: 历史数值数组
            forecasts: 预测结果字典 {模型名: 预测值}
            forecast_times: 预测时间数组
            
        Returns:
            go.Figure: plotly图表对象
        """
        fig = go.Figure()
        
        # 历史数据
        fig.add_trace(go.Scatter(
            x=historical_times,
            y=historical_values,
            mode='lines+markers',
            name='历史数据',
            line=dict(color=self.colors['original'], width=2),
            marker=dict(size=4),
            hovertemplate='<b>时间</b>: %{x}<br><b>数值</b>: %{y:.2f}<extra></extra>'
        ))
        
        # 预测数据
        colors = px.colors.qualitative.Set1
        for i, (model_name, forecast_values) in enumerate(forecasts.items()):
            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=forecast_times,
                y=forecast_values,
                mode='lines+markers',
                name=f'{model_name}预测',
                line=dict(color=color, width=2, dash='dash'),
                marker=dict(size=4, symbol='diamond'),
                hovertemplate=f'<b>时间</b>: %{{x}}<br><b>{model_name}预测</b>: %{{y:.2f}}<extra></extra>'
            ))
        
        # 添加分界线
        if len(historical_times) > 0 and len(forecast_times) > 0:
            boundary_x = historical_times[-1]
            all_values = list(historical_values)
            for forecast_values in forecasts.values():
                all_values.extend(forecast_values)

            y_range = [min(all_values), max(all_values)]

            # 处理日期时间类型的边界线
            try:
                fig.add_vline(
                    x=boundary_x,
                    line_dash="dot",
                    line_color="gray",
                    annotation_text="预测起点",
                    annotation_position="top"
                )
            except Exception:
                # 如果添加垂直线失败，添加一个形状代替
                fig.add_shape(
                    type="line",
                    x0=boundary_x, x1=boundary_x,
                    y0=y_range[0], y1=y_range[1],
                    line=dict(color="gray", dash="dot"),
                )
        
        fig.update_layout(
            title='多模型预测结果对比',
            xaxis_title='时间',
            yaxis_title='数值',
            hovermode='x unified',
            template='plotly_white',
            height=600,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig
    
    def create_metrics_chart(self, metrics: dict) -> go.Figure:
        """
        创建评估指标图表
        
        Args:
            metrics: 评估指标字典
            
        Returns:
            go.Figure: plotly图表对象
        """
        models = list(metrics.keys())
        metric_names = list(metrics[models[0]].keys()) if models else []
        
        fig = make_subplots(
            rows=1, cols=len(metric_names),
            subplot_titles=metric_names,
            specs=[[{"type": "bar"}] * len(metric_names)]
        )
        
        colors = px.colors.qualitative.Set1
        
        for i, metric_name in enumerate(metric_names):
            values = [metrics[model][metric_name] for model in models]
            
            fig.add_trace(
                go.Bar(
                    x=models,
                    y=values,
                    name=metric_name,
                    marker_color=colors[i % len(colors)],
                    showlegend=False
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='模型评估指标对比',
            height=400,
            template='plotly_white'
        )
        
        return fig
