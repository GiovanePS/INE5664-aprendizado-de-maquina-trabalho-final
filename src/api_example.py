# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset

# # Exemplo de loop de treinamento em Pytorch. Nossa API vai ser parecida
# def pytorch_train(lambd):
#     # dados mock
#     x = torch.randn(100, 10) # 100 amostras, 10 features
#     y = torch.randn(100, 1) # 100 labels

#     dataset = TensorDataset(x, y)
#     dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

#     # modelo simples
#     model = nn.Linear(10, 1) # 10 features de entrada, 1 saída
#     # No nosso caso, teria que ser o Sequential, com as camadas definidas pelo usuário.
#     # Exemplo:
#     # model = models.Sequential()
#     # model.add(layers.Flatten(input_shape=(28, 28)))
#     #
#     # model.add(layers.Dense(128, kernel_initializer='glorot_uniform', activation='relu'))
#     # model.add(layers.Dense(64, kernel_initializer='glorot_uniform', activation='relu'))
#     #
#     # model.add(layers.Dense(
#     #     10, kernel_initializer='glorot_uniform', activation='softmax'))
#     #
#     # model.compile(optimizer='adam',
#     #             loss='sparse_categorical_crossentropy',
#     #             metrics=['accuracy'])

#     criterion = nn.MSELoss() # Vamos fazer igual: Transformar em classes e passar a função para ser usada no loop de treinamento
#     optimizer = optim.SGD(model.parameters(), lr=0.01) # Mesma coisa aqui.

#     num_epochs = 5

#     for epoch in range(num_epochs):
#         for inputs, targets in dataloader:
#             optimizer.zero_grad()
#             outputs = model(inputs)
#             loss = criterion(outputs, targets)

#             # adiciona regularizaçao L2 se lambd > 0
#             if lambd > 0:
#                 l2_reg = sum(param.pow(2.0).sum() for param in model.parameters())
#                 loss += lambd * l2_reg

#             loss.backward()
#             optimizer.step()

#         print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

import numpy as np
from layertrons.activations import (
    relu, relu_derivative,
    sigmoid, sigmoid_derivative,
    tanh, tanh_derivative,
    leaky_relu, elu, softmax
)

from layertrons.models import Model
from layertrons.losses import mean_square_error, mean_square_error_derivative


from layertrons.weights import (
    xavier_uniform, xavier_normal, he_initialization
)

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
print("xavier_uniform(3,2):", xavier_uniform(3,2))
print("xavier_normal(3,2):", xavier_normal(3,2))
print("he_initialization(3,2):", he_initialization(3,2))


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