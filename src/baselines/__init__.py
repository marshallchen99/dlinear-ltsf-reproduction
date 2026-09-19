"""非神经网络对比基线子包。"""
from .statistical import (
    extract_windows,
    last_value,
    historical_mean,
    linear_regression,
    arima,
)

__all__ = ["extract_windows", "last_value", "historical_mean",
           "linear_regression", "arima"]
