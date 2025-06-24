[🇨🇳 中文](README.md) | [🇺🇸 English](README_EN.md)

# 📈 时间序列预测分析器

一个基于Python和Streamlit的交互式时间序列预测分析工具，支持多种预测算法和可视化对比。

## 🎯 功能特点

### 📊 数据分析
- 支持CSV和Excel文件上传
- 自动检测时间列和数值列
- 交互式数据可视化
- 数据范围选择功能

### 🔮 预测模型
- **移动平均**: 基于历史数据的简单平均，适用于平稳时间序列
- **指数平滑**: 对近期数据赋予更高权重，适用于有趋势的数据
- **线性回归**: 线性趋势预测，适用于有明显线性趋势的数据
- **多项式回归**: 非线性趋势预测，适用于复杂趋势模式

### 📈 可视化对比
- 原始数据与预测结果对比
- 多模型预测结果比较
- 交互式图表操作（缩放、平移、悬停）
- 预测起点标识

### 📊 评估指标
- **MAE** (平均绝对误差): 预测值与实际值的平均绝对差异
- **RMSE** (均方根误差): 对大误差更敏感的评估指标
- **MAPE** (平均绝对百分比误差): 相对误差的百分比表示
- **R²** (决定系数): 模型解释数据变异的程度

## 🚀 快速开始

### 环境要求
- Python 3.12+
- uv包管理器

### 安装依赖
```bash
# 克隆项目
git clone https://github.com/zym9863/Time-Series-Forecast-Analyzer.git
cd Time-Series-Forecast-Analyzer

# 安装依赖
uv sync
```

### 运行应用
```bash
uv run streamlit run main.py
```

应用将在浏览器中打开，默认地址为 `http://localhost:8501`

## 📖 使用指南

### 1. 数据上传
- 点击左侧边栏的"选择CSV或Excel文件"上传您的数据
- 或者点击"使用示例数据"体验功能

### 2. 数据配置
- 选择时间列（可选，如果没有时间列将使用索引）
- 选择要预测的数值列

### 3. 数据范围选择
- 使用滑块选择用于预测的数据范围
- 可视化图表会高亮显示选中的数据

### 4. 预测设置
- 选择预测模型
- 设置预测步数
- 调整模型参数（如移动平均的窗口大小、指数平滑的平滑系数等）

### 5. 查看结果
- 预测结果图表对比
- 预测数据表格
- 模型评估指标

## 📁 项目结构

```
Time-Series-Forecast-Analyzer/
├── main.py                 # 主应用程序
├── src/                    # 源代码目录
│   ├── __init__.py
│   ├── data_processor.py   # 数据处理模块
│   ├── forecasting_models.py  # 预测算法模块
│   ├── visualization.py   # 可视化模块
│   └── evaluation_metrics.py  # 评估指标模块
├── tests/                  # 测试目录
│   ├── __init__.py
│   ├── test_data_processor.py
│   ├── test_forecasting_models.py
│   └── test_evaluation_metrics.py
├── pyproject.toml         # 项目配置
└── README.md              # 项目说明
```

## 🧪 运行测试

```bash
# 运行所有测试
uv run python -m pytest tests/ -v

# 运行特定测试文件
uv run python -m pytest tests/test_data_processor.py -v
```

## 📊 数据格式要求

### CSV/Excel文件格式
- 至少包含一列数值数据
- 可选包含时间列（日期、时间戳等）
- 支持的时间格式：YYYY-MM-DD、YYYY/MM/DD、时间戳等

### 示例数据格式
```csv
日期,销售额
2023-01-01,100
2023-01-02,120
2023-01-03,110
...
```

## 🔧 技术栈

- **Python 3.12+**: 主要编程语言
- **Streamlit**: Web界面框架
- **Pandas**: 数据处理
- **NumPy**: 数值计算
- **Plotly**: 交互式图表
- **Scikit-learn**: 机器学习算法
- **uv**: 包管理器

## 🤝 贡献指南

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📝 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 🐛 问题反馈

如果您发现任何问题或有改进建议，请在 [Issues](../../issues) 页面提交。

## 📚 更多信息

- [Streamlit 文档](https://docs.streamlit.io/)
- [Plotly 文档](https://plotly.com/python/)
- [Pandas 文档](https://pandas.pydata.org/docs/)
- [Scikit-learn 文档](https://scikit-learn.org/stable/)