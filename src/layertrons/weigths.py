import numpy as np

# TODO: transformar em classes para passar tipagem para o modelo.

# Uniform Xavier (ou Glorot) Initialization
def xavier_uniform(n_inputs: int, n_output: int) -> np.ndarray:
    """Initialize weights using Xavier uniform distribution."""
    limit = (6 / (n_inputs + n_output)) ** 0.5
    return np.random.uniform(-limit, limit, (n_inputs, n_output))

# Normal Xavier (ou Glorot) Initialization
def xavier_normal(n_inputs: int, n_output: int) -> np.ndarray:
    """Initialize weights using Xavier normal distribution."""
    limit = (2 / (n_inputs + n_output)) ** 0.5
    return np.random.normal(0, limit, (n_inputs, n_output))

# He Initialization
def he_initialization(n_inputs: int, n_output: int) -> np.ndarray:
    """Initialize weights using He initialization."""
    limit = (2 / n_inputs) ** 0.5
    return np.random.normal(0, limit, (n_inputs, n_output))
