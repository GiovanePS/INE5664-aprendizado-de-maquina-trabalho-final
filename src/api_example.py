# Arquivo para teste da API

import numpy as np
from layertrons.activations import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
    leaky_relu,
    elu,
    softmax,
)

from layertrons.models import Model
from layertrons.losses import mean_square_error, mean_square_error_derivative


from layertrons.weights import xavier_uniform, xavier_normal, he_initialization

from layertrons.layers import Dense

print("=== TESTANDO ATIVAÇÕES ===")
x = np.array([[-1, 0, 2]])

print("relu:", relu(x))
print("relu_derivative:", relu_derivative(x))

print("sigmoid:", sigmoid(x))
print("sigmoid_derivative:", sigmoid_derivative(x))

print("tanh:", tanh(x))
print("tanh_derivative:", tanh_derivative(x))

print("leaky_relu:", leaky_relu(x))
print("elu:", elu(x))

print("softmax:", softmax(np.array([[1.0, 2.0, 3.0]])))

print("\n=== TESTANDO INICIALIZAÇÃO ===")
print("xavier_uniform(3,2):", xavier_uniform(3, 2))
print("xavier_normal(3,2):", xavier_normal(3, 2))
print("he_initialization(3,2):", he_initialization(3, 2))


print("\n=== TESTE DA DENSE ===")

# 4 amostras, 3 inputs
X = np.random.randn(4, 3)

layer = Dense(3, 2, activation="relu", initializer="xavier_uniform")

# Teste do forward
A = layer.forward(X)
print("Saída do forward A:", A)

# Simula um gradiente vindo da camada seguinte
dA = np.random.randn(4, 2)

# Teste do backward
dX = layer.backward(dA)

print("dW:", layer.dW)
print("db:", layer.db)
print("dX:", dX)
