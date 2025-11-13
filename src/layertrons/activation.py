import math

# ReLU
def relu(x):
    """Interval: [0, +inf)"""
    return max(0, x)

# Sigmoid
def sigmoid(x):
    """ Interval: (0, 1)
        Derivative: sigmoid(x) * (1 - sigmoid(x))
    """
    return 1 / (1 + math.exp(-x))

# Tanh
def tanh(x):
    """ Interval: (-1, 1)
        Derivative: 1 - tanh(x) ** 2
    """
    # alternativamente, a lib math do python possui a função tanh:
    # return math.tanh(x)
    # equivalente à implementação manual:
    return (1 - math.exp(-2 * x)) / (1 + math.exp(-2 * x))

# TODO: Implementar mais 3 funções de ativação. Foi pedido para implementar 6 no total.
