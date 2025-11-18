# Por enquanto essas funções ficarão aqui. Talvez futuramente a gente mova elas para outros arquivos.

import numpy as np

# Utils


# Talvez seja útil
# TODO: arrumar isso aqui
def get_dataset(dataset_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load dataset from a given path."""
    data = np.loadtxt(dataset_path, delimiter=",")
    X = data[:, :-1]
    y = data[:, -1].reshape((-1, 1))
    return X, y


def synthetic_data(
    weight: list[float], bias: float, num_examples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate y = Xw + b + noise.
    X equivale às features.
    Y às labels correspondentes.
    """
    X = np.random.normal(0, 1, (num_examples, len(weight)))
    y = np.dot(X, weight) + bias
    y += np.random.normal(0, 0.01, y.shape)
    return X, y.reshape((-1, 1))


# Funções de erro
