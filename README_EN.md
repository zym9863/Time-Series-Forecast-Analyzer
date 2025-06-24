[🇨🇳 中文](README.md) | [🇺🇸 English](README_EN.md)

# 📈 Time Series Forecast Analyzer

An interactive time series forecasting analysis tool based on Python and Streamlit, supporting multiple forecasting algorithms and visual comparisons.

## 🎯 Features

### 📊 Data Analysis
- Supports CSV and Excel file uploads
- Automatic detection of time and value columns
- Interactive data visualization
- Data range selection

### 🔮 Forecasting Models
- **Moving Average**: Simple average based on historical data, suitable for stationary time series
- **Exponential Smoothing**: Assigns higher weights to recent data, suitable for trending data
- **Linear Regression**: Linear trend forecasting, suitable for data with obvious linear trends
- **Polynomial Regression**: Nonlinear trend forecasting, suitable for complex trend patterns

### 📈 Visualization Comparison
- Comparison of original data and forecast results
- Comparison of multiple model forecast results
- Interactive chart operations (zoom, pan, hover)
- Forecast starting point marker

### 📊 Evaluation Metrics
- **MAE** (Mean Absolute Error): Average absolute difference between predicted and actual values
- **RMSE** (Root Mean Square Error): More sensitive to large errors
- **MAPE** (Mean Absolute Percentage Error): Percentage representation of relative error
- **R²** (Coefficient of Determination): Degree to which the model explains data variation

## 🚀 Quick Start

### Requirements
- Python 3.12+
- uv package manager

### Install Dependencies
```bash
# Clone the project
git clone https://github.com/zym9863/Time-Series-Forecast-Analyzer.git
cd Time-Series-Forecast-Analyzer

# Install dependencies
uv sync
```

### Run the Application
```bash
uv run streamlit run main.py
```

The app will open in your browser at `http://localhost:8501` by default.

## 📖 User Guide

### 1. Data Upload
- Click "Select CSV or Excel file" in the left sidebar to upload your data
- Or click "Use sample data" to try the features

### 2. Data Configuration
- Select the time column (optional, if not present, the index will be used)
- Select the value column to forecast

### 3. Data Range Selection
- Use the slider to select the data range for forecasting
- The visualization chart will highlight the selected data

### 4. Forecast Settings
- Choose the forecasting model
- Set the number of forecast steps
- Adjust model parameters (e.g., moving average window size, exponential smoothing factor, etc.)

### 5. View Results
- Forecast result chart comparison
- Forecast data table
- Model evaluation metrics

## 📁 Project Structure

```
Time-Series-Forecast-Analyzer/
├── main.py                 # Main application
├── src/                    # Source code directory
│   ├── __init__.py
│   ├── data_processor.py   # Data processing module
│   ├── forecasting_models.py  # Forecasting algorithms module
│   ├── visualization.py   # Visualization module
│   └── evaluation_metrics.py  # Evaluation metrics module
├── tests/                  # Test directory
│   ├── __init__.py
│   ├── test_data_processor.py
│   ├── test_forecasting_models.py
│   └── test_evaluation_metrics.py
├── pyproject.toml         # Project configuration
└── README.md              # Project documentation
```

## 🧪 Run Tests

```bash
# Run all tests
uv run python -m pytest tests/ -v

# Run a specific test file
uv run python -m pytest tests/test_data_processor.py -v
```

## 📊 Data Format Requirements

### CSV/Excel File Format
- Must contain at least one value column
- Optional time column (date, timestamp, etc.)
- Supported time formats: YYYY-MM-DD, YYYY/MM/DD, timestamp, etc.

### Sample Data Format
```csv
Date,Sales
2023-01-01,100
2023-01-02,120
2023-01-03,110
...
```

## 🔧 Tech Stack

- **Python 3.12+**: Main programming language
- **Streamlit**: Web interface framework
- **Pandas**: Data processing
- **NumPy**: Numerical computation
- **Plotly**: Interactive charts
- **Scikit-learn**: Machine learning algorithms
- **uv**: Package manager

## 🤝 Contribution Guide

1. Fork the project
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🐛 Feedback

If you find any issues or have suggestions, please submit them on the [Issues](../../issues) page.

## 📚 More Information

- [Streamlit Docs](https://docs.streamlit.io/)
- [Plotly Docs](https://plotly.com/python/)
- [Pandas Docs](https://pandas.pydata.org/docs/)
- [Scikit-learn Docs](https://scikit-learn.org/stable/)
