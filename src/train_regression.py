import numpy as np
import pandas as pd
import os
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative


def train_regression():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    df = pd.read_csv("datasets/housing.csv", encoding="ISO-8859-1")

    # print(df.head())
    # print(df.head())

    df = pd.get_dummies(df, columns=["ocean_proximity"])

    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    y = np.log1p(y)

    # print("Valores nulos em X:")
    # print(X.isnull().sum())
    # print("Valores nulos em y:")
    # print(y.isnull().sum())

    X = X.fillna(X.mean())
    y = y.fillna(y.mean())

    # print("Valores nulos após o preenchimento em X:")
    # print(X.isnull().sum())

    # print("Verificando colunas com valores constantes:")
    # print((X.nunique() == 1).sum())

    X = X.loc[:, X.nunique() > 1]

    # Normalização Min-Max manual (por coluna) - operamos somente em colunas numéricas
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X_num = X[numeric_cols].fillna(X[numeric_cols].mean())

    # Remove colunas constantes (após preenchimento)
    X_num = X_num.loc[:, X_num.nunique() > 1]

    X_min = X_num.min()
    X_max = X_num.max()
    denom = X_max - X_min
    # Evita divisão por zero quando a coluna é constante
    denom[denom == 0] = 1.0
    X_scaled = ((X_num - X_min) / denom).values

    # print("Min e Max dos dados normalizados:")
    # print(X_scaled.min(axis=0))
    # print(X_scaled.max(axis=0))

    model = Model(
        layers=[
            Dense(
                X_scaled.shape[1], 64, activation="relu", initializer="xavier_uniform"
            ),
            Dense(64, 32, activation="relu", initializer="xavier_uniform"),
            Dense(32, 1, activation=None, initializer="xavier_uniform"),
        ],
        loss=mean_square_error,
        dloss=mean_square_error_derivative,
    )

    model.compile(
        loss=mean_square_error,
        loss_derivative=mean_square_error_derivative,
        learning_rate=0.001,
    )

    model.fit(
        X_scaled,
        y.values if hasattr(y, "values") else y,
        epochs=100,
        batch_size=128,
        problem_type="regression",
    )

    predictions = model.predict(X_scaled)

    # print("Predictions:")
    # print(predictions)
