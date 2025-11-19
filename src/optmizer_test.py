"""Demo rápido para verificar otimizadores (SGD e Adam).

Gera um dataset sintético y = Xw + b + noise e treina um modelo simples (uma Dense)
com MSE usando os dois otimizadores. Imprime perdas iniciais e finais para cada
otimizador para verificar se a otimização está funcionando.
"""

import numpy as np

from layertrons.utils import synthetic_data
from layertrons.layers import Dense
from layertrons.models import Model
from layertrons.losses import mean_square_error, mean_square_error_derivative
from layertrons.optimizers import SGD, Adam


def run_demo(optimizer, name, epochs=25, batch_size=32):
    print(f"\n--- Demo: {name} ---")

    np.random.seed(42)

    # parâmetros verdadeiros p geração de dados sintéticos
    true_w = [2.0, -3.0]
    true_b = 0.5

    X, y = synthetic_data(true_w, true_b, num_examples=300)

    # cria modelo simples: Dense linear -> 1 saída
    model = Model(
        Dense(len(true_w), 1, activation="linear", initializer="xavier_uniform"),
        mean_square_error,
        mean_square_error_derivative,
        optimizer=optimizer,
    )

    initial_loss = mean_square_error(y, model.predict(X))
    print(f"Initial loss: {initial_loss:.6f}")

    # Treinando o modelo com os dados sintéticos
    model.fit(X, y, "regression", epochs=epochs, batch_size=batch_size)

    final_loss = mean_square_error(y, model.predict(X))
    print(f"Final loss: {final_loss:.6f}")
    print(f"Loss decreased: {initial_loss > final_loss}\n")


if __name__ == "__main__":
    sgd = SGD(lr=0.05, momentum=0.9)
    adam = Adam(lr=0.01)

    # Definindo os otimizadores com as respectivas taxas de aprendizado e parâmetros

    run_demo(sgd, "SGD (lr=0.05, momentum=0.9)")
    run_demo(adam, "Adam (lr=0.01)")
