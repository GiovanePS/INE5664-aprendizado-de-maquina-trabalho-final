# Por enquanto essas funções ficarão aqui. Talvez futuramente a gente mova elas para outros arquivos.

import math
import numpy as np

# Utils

# Talvez seja útil
def get_dataset(dataset_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load dataset from a given path."""
    data = np.loadtxt(dataset_path, delimiter=',')
    X = data[:, :-1]
    y = data[:, -1].reshape((-1, 1))
    return X, y

def synthetic_data(weight: list[float], bias: float, num_examples: int) -> tuple[np.ndarray, np.ndarray]:
    """ Generate y = Xw + b + noise.
        X equivale às features.
        Y às labels correspondentes.
    """
    X = np.random.normal(0, 1, (num_examples, len(weight)))
    y = np.dot(X, weight) + bias
    y += np.random.normal(0, 0.01, y.shape)
    return X, y.reshape((-1, 1))

# Funções de erro

# MSE
def mean_square_error(y_true: list[float], y_pred: list[float]) -> float:
    sum = 0
    n = len(y_true)
    for yt, yp in zip(y_true, y_pred):
        sum += (yt - yp) ** 2

    return sum / n

# RMSE
def root_mean_square_error(y_true: list[float], y_pred: list[float]) -> float:
    mse = mean_square_error(y_true, y_pred)
    return mse ** 0.5 # mesmo que raiz quadrada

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
def categorical_cross_entropy(y_true: list[list[float]], y_pred: list[list[float]]) -> float:
    sum = 0
    n = len(y_true)
    for yt, yp in zip(y_true, y_pred):
        for true_val, pred_val in zip(yt, yp):
            # evitar log(0)
            pred_val = min(max(pred_val, 1e-15), 1 - 1e-15)
            sum += true_val * math.log(pred_val)

    return -sum / n
