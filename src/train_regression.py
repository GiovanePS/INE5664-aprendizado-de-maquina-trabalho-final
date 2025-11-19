import numpy as np
import pandas as pd
import os
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative


def train_regression():
    os.chdir(
        os.path.dirname(os.path.abspath(__file__))
    )  # Auxilia encontrar o diretório de trabalho para leitura da base

    df = pd.read_csv(
        "datasets/housing.csv", encoding="ISO-8859-1"
    )  # Leitura do DataSet

    df = pd.get_dummies(
        df, columns=["ocean_proximity"]
    )  # One-hot-encoding para coluna com dados categóricos

    X = df.drop("median_house_value", axis=1)  # Separando variável independente
    y = df["median_house_value"]

    y = np.log1p(
        y
    )  # Aplicando transformação logarítmica para reduzir a variação de valores em 'y'

    X = X.fillna(X.mean())  # Preenchendo valores ausentes com a média de cada coluna
    y = y.fillna(y.mean())

    X = X.loc[:, X.nunique() > 1]

    # Normalização manual (por coluna)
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

    # Criando o modelo de rede neural com 3 camadas densas
    model = Model(
        layers=[
            Dense(8, 32, activation="relu", initializer="xavier_uniform"),
            Dense(32, 32, activation="relu", initializer="xavier_uniform"),
            Dense(32, 1, activation="linear", initializer="xavier_uniform"),
        ],
        loss=mean_square_error,
        dloss=mean_square_error_derivative,
    )

    # Compilando o modelo com taxa de aprendizado definida e a função de perda

    model.compile(
        loss=mean_square_error,
        loss_derivative=mean_square_error_derivative,
        learning_rate=0.0009,
    )

    # Treinando o modelo com dados normalizados
    model.fit(
        X_scaled,
        y.values if hasattr(y, "values") else y,
        epochs=100,
        batch_size=16,
        problem_type="regression",
    )
