import pandas as pd
import numpy as np
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import (
    mean_square_error,
    mean_square_error_derivative,
    binary_cross_entropy,
    binary_cross_entropy_derivative,
)
from layertrons.optimizers import Adam
from layertrons.utils import get_dataset
import os


def train_binary_classification():
    cols = [
        "fLength",
        "fWidth",
        "fSize",
        "fConc",
        "fConc1",
        "fAsym",
        "fM3Long",
        "fM3Trans",
        "fAlpha",
        "fDist",
        "class",
    ]

    data_path = "datasets/magic04.data"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path, names=cols)
        df["class"] = (df["class"] == "g").astype(int)  # transform labels em 0 e 1
    else:
        # fallback: criar um dataset sintético pequeno para smoke-test
        print(f"Aviso: '{data_path}' não encontrado. Usando dataset sintético para teste.")
        n = 200
        rng = np.random.RandomState(42)
        X_syn = rng.normal(size=(n, len(cols) - 1))
        y_syn = (rng.rand(n) > 0.5).astype(int)
        df = pd.DataFrame(X_syn, columns=cols[:-1])
        df["class"] = y_syn

    inputs = len(df.columns) - 1  # número de features menos a coluna class
    outputs = 1  # número de saídas (1 saída com sigmoid para classificação binária)

    model = Model(
        Dense(inputs, outputs, activation="sigmoid"),
        binary_cross_entropy,
        binary_cross_entropy_derivative,
    )
    # assign an optimizer (Adam is a good default)
    model.optimizer = Adam(lr=0.01)

    # Ver como pegar esse valor dinamicamente.
    batch_size = 32  # linhas do dataset
    epochs = 10  # Reduzido para testar mais rápido

    # Especificando explicitamente que é um problema de classificação binária
    X = df[df.columns[:-1]].values.astype(float)
    y = df["class"].values.astype(int)

    history = model.fit(X, y, "binary", epochs=epochs, batch_size=batch_size, verbose=1)

    # Avaliação final
    metrics = model.evaluate(X, y, problem_type="binary")
    print("Final metrics:", metrics)

    # TODO:
    # train, validation, test = layertrons.load_data()


if __name__ == "__main__":
    train_binary_classification()
