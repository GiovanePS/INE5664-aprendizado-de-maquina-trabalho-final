import numpy as np
import math

# TODO: transformar em classes para passar tipagem para o modelo.


# Uniform Xavier (ou Glorot) Initialization
def xavier_uniform(n_inputs: int, n_outputs: int) -> np.ndarray:
    """Initialize weights using Xavier uniform distribution."""
    limit = (6 / (n_inputs + n_outputs)) ** 0.5
    return np.random.uniform(-limit, limit, (n_inputs, n_outputs))


# Normal Xavier (ou Glorot) Initialization
def xavier_normal(n_inputs: int, n_outputs: int) -> np.ndarray:
    """Initialize weights using Xavier normal distribution."""
    std = (2 / (n_inputs + n_outputs)) ** 0.5
    return np.random.normal(0, std, (n_inputs, n_outputs))


# He Initialization
def he_initialization(n_inputs: int, n_outputs: int) -> np.ndarray:
    """Initialize weights using He initialization."""
    std = (2 / n_inputs) ** 0.5
    return np.random.normal(0, std, (n_inputs, n_outputs))
