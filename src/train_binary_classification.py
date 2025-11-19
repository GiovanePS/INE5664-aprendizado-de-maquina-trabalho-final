import pandas as pd
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative
from layertrons.utils import get_dataset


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
    
    df = pd.read_csv("datasets/magic04.data", names=cols)
    df["class"] = (df["class"] == "g").astype(int)  # transform labels em 0 e 1

    inputs = len(df.columns) - 1  # número de features menos a coluna class
    outputs = 1  # número de saídas (1 saída com sigmoid para classificação binária)

    model = Model(
        Dense(inputs, outputs, activation="sigmoid"),
        mean_square_error,
        mean_square_error_derivative,
    )

    # Ver como pegar esse valor dinamicamente.
    batch_size = 32  # linhas do dataset
    epochs = 10  # Reduzido para testar mais rápido

    # Especificando explicitamente que é um problema de classificação binária
    model.fit(df[df.columns[:-1]].values, df["class"], "binary", epochs, batch_size)

    # TODO:
    # Algo do tipo é importante.
    # train, validation, test = layertrons.load_data()
