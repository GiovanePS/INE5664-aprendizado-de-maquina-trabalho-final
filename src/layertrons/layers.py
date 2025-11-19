# Arquivo para configuração das camadas da rede neural

import numpy as np
from layertrons.activations import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
    leaky_relu,
    leaky_relu_derivative,
    elu,
    elu_derivative,
    linear,
    linear_derivative,
)

from layertrons.weights import xavier_uniform, xavier_normal, he_initialization

ACTIVATIONS = {
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "leaky_relu": (leaky_relu, leaky_relu_derivative),
    "elu": (elu, elu_derivative),
    "linear": (linear, linear_derivative),
    # softmax no model so p crossentropy
}

INITIALIZERS = {
    "xavier_uniform": xavier_uniform,
    "xavier_normal": xavier_normal,
    "he": he_initialization,
}


class Dense:
    def __init__(
        self, n_inputs, n_outputs, activation="relu", initializer="xavier_uniform"
    ):
        # pesos
        self.W = INITIALIZERS[initializer](n_inputs, n_outputs)
        self.b = np.zeros((1, n_outputs))

        # Verificar se a ativação é None, e se for, configurar como identidade
        if activation is None:
            self.activation = lambda x: x  # função identidade
            self.activation_derivative = lambda x: np.ones_like(
                x
            )  # derivada da identidade é 1
        else:
            # ativação
            self.activation_name = activation
            self.activation, self.activation_derivative = ACTIVATIONS[activation]

        # variaveis backward
        self.X = None
        self.Z = None
        self.A = None

        # gradientes
        self.dW = None
        self.db = None

    def forward(self, X):
        self.X = X
        self.Z = np.dot(X, self.W) + self.b
        self.A = self.activation(self.Z)
        return self.A

    def backward(self, dA):
        # dZ = dA * ativação'(Z) (((derivada da ativacao)))
        dZ = dA * self.activation_derivative(self.Z)

        # dW = X^T * dZ (((gradiente dos pesos)))
        self.dW = np.dot(self.X.T, dZ)

        # db = soma sobre as linhas
        self.db = np.sum(dZ, axis=0, keepdims=True)

        # gradiente que volta para a camada anterior
        dX = np.dot(dZ, self.W.T)

        return dX

    def update_params(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db
