"""
时间序列预测分析器
主界面应用程序
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_processor import DataProcessor
from forecasting_models import ForecastingModels
from visualization import TimeSeriesVisualizer
from evaluation_metrics import EvaluationMetrics


def main():
    st.set_page_config(
        page_title="时间序列预测分析器",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("📈 时间序列预测分析器")
    st.markdown("---")

    # 初始化组件
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
    if 'forecasting_models' not in st.session_state:
        st.session_state.forecasting_models = ForecastingModels()
    if 'visualizer' not in st.session_state:
        st.session_state.visualizer = TimeSeriesVisualizer()
    if 'evaluator' not in st.session_state:
        st.session_state.evaluator = EvaluationMetrics()

    # 侧边栏
    with st.sidebar:
        st.header("🔧 控制面板")

        # 数据上传部分
        st.subheader("1. 数据上传")
        uploaded_file = st.file_uploader(
            "选择CSV或Excel文件",
            type=['csv', 'xlsx', 'xls'],
            help="上传包含时间序列数据的文件"
        )

        # 示例数据选项
        if st.button("使用示例数据"):
            sample_data = st.session_state.data_processor.create_sample_data()
            st.session_state.data_processor.data = sample_data
            st.success("示例数据已加载！")
            st.rerun()

    # 主界面内容
    if uploaded_file is not None:
        # 加载数据
        if st.session_state.data_processor.load_data_from_upload(uploaded_file):
            st.success("✅ 数据加载成功！")
            show_data_analysis()
    elif st.session_state.data_processor.data is not None:
        # 使用示例数据或已加载的数据
        show_data_analysis()
    else:
        # 显示欢迎页面
        show_welcome_page()


def show_welcome_page():
    """显示欢迎页面"""
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("""
        ## 🎯 功能特点

        ### 📊 数据分析
        - 支持CSV和Excel文件上传
        - 自动检测时间列和数值列
        - 交互式数据可视化

        ### 🔮 预测模型
        - **移动平均**: 基于历史数据的简单平均
        - **指数平滑**: 对近期数据赋予更高权重
        - **线性回归**: 线性趋势预测
        - **多项式回归**: 非线性趋势预测

        ### 📈 可视化对比
        - 原始数据与预测结果对比
        - 多模型预测结果比较
        - 交互式图表操作

        ### 📊 评估指标
        - MAE (平均绝对误差)
        - RMSE (均方根误差)
        - MAPE (平均绝对百分比误差)
        - R² (决定系数)

        ---

        ### 🚀 开始使用
        1. 在左侧上传您的数据文件，或点击"使用示例数据"
        2. 选择时间列和数值列
        3. 选择预测模型和参数
        4. 查看预测结果和评估指标
        """)


def show_data_analysis():
    """显示数据分析界面"""
    data_processor = st.session_state.data_processor

    # 数据预览
    st.subheader("📋 数据预览")
    if data_processor.data is not None:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.dataframe(data_processor.data.head(10), use_container_width=True)

        with col2:
            info = data_processor.get_data_info()
            st.metric("数据点数量", info.get('total_points', 0))
            st.metric("列数", len(info.get('columns', [])))

    # 列选择
    st.subheader("🎯 列选择")
    time_candidates, value_candidates = data_processor.detect_columns()

    col1, col2 = st.columns(2)

    with col1:
        time_column = st.selectbox(
            "选择时间列 (可选)",
            ["无"] + time_candidates + [col for col in data_processor.data.columns if col not in time_candidates],
            help="选择包含时间信息的列，如果没有时间列将使用索引"
        )
        time_column = None if time_column == "无" else time_column

    with col2:
        value_column = st.selectbox(
            "选择数值列 *",
            value_candidates + [col for col in data_processor.data.columns if col not in value_candidates],
            help="选择要进行预测的数值列"
        )

    if value_column and data_processor.set_columns(time_column, value_column):
        show_forecasting_interface()


def show_forecasting_interface():
    """显示预测界面"""
    data_processor = st.session_state.data_processor
    forecasting_models = st.session_state.forecasting_models
    visualizer = st.session_state.visualizer
    evaluator = st.session_state.evaluator

    # 获取时间序列数据
    times, values = data_processor.get_time_series()

    if len(values) == 0:
        st.error("没有有效的数据点")
        return

    # 数据可视化
    st.subheader("📊 数据可视化")
    fig = visualizer.plot_original_data(times, values)
    st.plotly_chart(fig, use_container_width=True)

    # 数据范围选择
    st.subheader("🎯 数据范围选择")
    col1, col2 = st.columns(2)

    with col1:
        start_idx = st.slider(
            "开始位置",
            0, len(values)-1, 0,
            help="选择用于预测的数据起始位置"
        )

    with col2:
        end_idx = st.slider(
            "结束位置",
            start_idx+1, len(values), len(values),
            help="选择用于预测的数据结束位置"
        )

    # 显示选择的数据范围
    if start_idx < end_idx:
        selected_times, selected_values = data_processor.get_data_range(start_idx, end_idx)
        fig_selection = visualizer.plot_data_with_selection(times, values, start_idx, end_idx)
        st.plotly_chart(fig_selection, use_container_width=True)

        # 预测设置
        show_prediction_settings(selected_times, selected_values)


def show_prediction_settings(selected_times, selected_values):
    """显示预测设置界面"""
    forecasting_models = st.session_state.forecasting_models
    visualizer = st.session_state.visualizer
    evaluator = st.session_state.evaluator

    st.subheader("🔮 预测设置")

    col1, col2 = st.columns([1, 1])

    with col1:
        # 模型选择
        model_name = st.selectbox(
            "选择预测模型",
            forecasting_models.get_available_models(),
            help="选择要使用的预测算法"
        )

        # 预测步数
        forecast_steps = st.number_input(
            "预测步数",
            min_value=1,
            max_value=100,
            value=10,
            help="要预测的未来时间点数量"
        )

    with col2:
        # 模型参数设置
        st.write("**模型参数**")
        model_params = forecasting_models.get_model_parameters(model_name)
        params = {'forecast_steps': forecast_steps}

        for param_name, param_config in model_params.items():
            if param_config['type'] == 'slider':
                params[param_name] = st.slider(
                    param_name,
                    min_value=param_config['min_value'],
                    max_value=param_config['max_value'],
                    value=param_config['value'],
                    step=param_config['step'],
                    help=param_config['help']
                )

    # 执行预测
    if st.button("🚀 开始预测", type="primary"):
        if forecasting_models.validate_parameters(model_name, params, len(selected_values)):
            show_prediction_results(model_name, selected_times, selected_values, params)


def show_prediction_results(model_name, selected_times, selected_values, params):
    """显示预测结果"""
    forecasting_models = st.session_state.forecasting_models
    visualizer = st.session_state.visualizer
    evaluator = st.session_state.evaluator

    # 执行预测
    with st.spinner("正在进行预测..."):
        forecast_values = forecasting_models.forecast(model_name, selected_values, params)

    if len(forecast_values) == 0:
        st.error("预测失败")
        return

    # 生成预测时间
    if len(selected_times) > 1 and hasattr(selected_times[0], 'timestamp'):
        # 如果是日期时间类型
        time_diff = selected_times[-1] - selected_times[-2]
        forecast_times = [selected_times[-1] + time_diff * (i+1) for i in range(len(forecast_values))]
        forecast_times = np.array(forecast_times)
    else:
        # 如果是数值索引
        last_time = selected_times[-1] if len(selected_times) > 0 else 0
        forecast_times = np.arange(last_time + 1, last_time + 1 + len(forecast_values))

    # 显示预测结果
    st.subheader("📈 预测结果")

    # 预测图表
    fig_forecast = visualizer.plot_forecast_comparison(
        selected_times, selected_values, forecast_times, forecast_values, model_name
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    # 预测数据表格
    col1, col2 = st.columns(2)

    with col1:
        st.write("**预测数据**")
        forecast_df = pd.DataFrame({
            '时间': forecast_times,
            '预测值': forecast_values
        })
        st.dataframe(forecast_df, use_container_width=True)

    with col2:
        # 如果有足够的历史数据，计算评估指标
        if len(selected_values) >= len(forecast_values):
            st.write("**评估指标**")
            test_actual = selected_values[-len(forecast_values):]
            metrics = evaluator.calculate_all_metrics(test_actual, forecast_values)
            metrics_df = evaluator.format_metrics_display(metrics)
            st.dataframe(metrics_df, use_container_width=True)


if __name__ == "__main__":
    main()
