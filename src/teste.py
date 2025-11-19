import numpy as np
import pandas as pd
import os
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative

# Mudando o diretório de trabalho para o local do script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Carregando o dataset
df = pd.read_csv("datasets/housing.csv", encoding="ISO-8859-1")

# Aplicando one-hot encoding para a coluna categórica 'ocean_proximity'
df = pd.get_dummies(df, columns=["ocean_proximity"])

# Separando a variável dependente (y) e as variáveis independentes (X)
X = df.drop("median_house_value", axis=1)  # Variáveis independentes
y = df["median_house_value"]  # Variável dependente

# Transformando y com a função log1p para reduzir a variação
y = np.log1p(y)

# Preenchendo valores ausentes com a média da coluna
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# Removendo colunas com apenas um valor único (não informativas)
X = X.loc[:, X.nunique() > 1]

# Selecionando apenas as colunas numéricas
numeric_cols = X.select_dtypes(include=[np.number]).columns
X_num = X[numeric_cols].fillna(X[numeric_cols].mean())  # Preenchendo valores ausentes

# Removendo colunas constantes
X_num = X_num.loc[:, X_num.nunique() > 1]

# Normalização Min-Max (manual)
X_min = X_num.min()
X_max = X_num.max()
denom = X_max - X_min
denom[denom == 0] = 1.0  # Evita divisão por zero

# Normalizando os dados
X_scaled = ((X_num - X_min) / denom).values

# Dividindo os dados em treinamento (80%) e teste (20%) manualmente
# Embaralhando os dados
np.random.seed(42)  # Para reprodutibilidade
indices = np.random.permutation(len(X_scaled))

# 80% para treino e 20% para teste
train_size = int(0.8 * len(X_scaled))

# Índices para treino e teste
train_indices = indices[:train_size]
test_indices = indices[train_size:]

# Dividindo os dados com base nos índices embaralhados
X_train = X_scaled[train_indices]
X_test = X_scaled[test_indices]
y_train = y.values[train_indices]
y_test = y.values[test_indices]

# Criando o modelo de rede neural
model = Model(
    layers=[
        Dense(8, 32, activation="relu", initializer="xavier_uniform"),
        Dense(32, 32, activation="relu", initializer="xavier_uniform"),
        Dense(32, 1, activation="linear", initializer="xavier_uniform"),
    ],
    loss=mean_square_error,
    dloss=mean_square_error_derivative,
)

# Compilando o modelo
model.compile(
    loss=mean_square_error,
    loss_derivative=mean_square_error_derivative,
    learning_rate=0.0009,
)

# Treinando o modelo com os dados de treinamento
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    problem_type="regression",
)

# Avaliação do modelo com o conjunto de teste
predictions = model.predict(X_test)
mse = mean_square_error(y_test, predictions)
print(f"Mean Squared Error on Test Data: {mse:.6f}")
