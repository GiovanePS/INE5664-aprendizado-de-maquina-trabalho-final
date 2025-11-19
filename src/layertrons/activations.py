import math
import numpy as np  # usar numpy pq math n funciona com matrizes


# ReLU
def relu(x):
    """Interval: [0, +inf)"""
    return np.maximum(0, x)


def relu_derivative(x):
    return np.where(x > 0, 1.0, 0.0)


# Sigmoid
def sigmoid(x):
    """Interval: (0, 1)
    Derivative: sigmoid(x) * (1 - sigmoid(x))
    """
    x = np.clip(x, -500, 500)  # evitar overflow
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


# Tanh
def tanh(x):
    """Interval: (-1, 1)
    Derivative: 1 - tanh(x) ** 2
    """
    # alternativamente, a lib math do python possui a função tanh:
    # return math.tanh(x)
    # equivalente à implementação manual:
    # return (1 - math.exp(-2 * x)) / (1 + math.exp(-2 * x))
    return np.tanh(x)


def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


# Leaky
def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)


def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha * x)


# Elu
def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))


def elu_derivative(x, alpha=1.0):
    return np.where(x > 0, 1.0, elu(x, alpha) + alpha)


# Softmax
def softmax(x):
    shift_x = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shift_x)
    return exps / np.sum(exps, axis=1, keepdims=True)


# Linear / Identity (útil para regressão)
def linear(x):
    return x


def linear_derivative(x):
    # derivative of identity is 1 for all inputs
    return np.ones_like(x)
