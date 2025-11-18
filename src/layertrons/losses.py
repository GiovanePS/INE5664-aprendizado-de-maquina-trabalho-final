import math
import numpy as np
from numpy.typing import NDArray


# MSE
def mean_square_error(y_true: list[float] | NDArray, y_pred: list[float] | NDArray) -> float:
    y_true = np.array(y_true).reshape(-1, 1)
    y_pred = np.array(y_pred)

    if len(y_pred.shape) == 1:
        y_pred = y_pred.reshape(-1, 1)

    mse = np.mean((y_true - y_pred) ** 2)
    return float(mse)


# MSE Derivative
def mean_square_error_derivative(
    y_true: list[float] | NDArray, y_pred: list[float] | NDArray
) -> list[float]:
    y_true = np.array(y_true).reshape(-1, 1)
    y_pred = np.array(y_pred)

    if len(y_pred.shape) == 1:
        y_pred = y_pred.reshape(-1, 1)

    n = y_true.shape[0]
    derivative = 2 * (y_pred - y_true) / n

    return derivative


# RMSE
def root_mean_square_error(y_true: list[float], y_pred: list[float]) -> float:
    mse = mean_square_error(y_true, y_pred)
    return mse**0.5  # mesmo que raiz quadrada


# MAE
def mean_absolute_error(y_true: list[float], y_pred: list[float]) -> float:
    sum = 0
    n = len(y_true)
    for yt, yp in zip(y_true, y_pred):
        sum += abs(yt - yp)

    return sum / n


# WARN: verify the following implementations. May be wrong.


# Binary Cross Entropy
def binary_cross_entropy(y_true: list[float], y_pred: list[float]) -> float:
    sum = 0
    n = len(y_true)
    for yt, yp in zip(y_true, y_pred):
        # evitar log(0)
        yp = min(max(yp, 1e-15), 1 - 1e-15)
        sum += yt * math.log(yp) + (1 - yt) * math.log(1 - yp)

    return -sum / n


# Categorical Cross Entropy
def categorical_cross_entropy(
    y_true: list[list[float]], y_pred: list[list[float]]
) -> float:
    sum = 0
    n = len(y_true)
    for yt, yp in zip(y_true, y_pred):
        for true_val, pred_val in zip(yt, yp):
            # evitar log(0)
            pred_val = min(max(pred_val, 1e-15), 1 - 1e-15)
            sum += true_val * math.log(pred_val)

    return -sum / n
