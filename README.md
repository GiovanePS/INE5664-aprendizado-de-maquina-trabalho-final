# Layertrons - Biblioteca de Redes Neurais

## Integrantes da Equipe

- Giovane Pimentel de Sousa - @giovane.sousa
- Guilherme Henriques do Carmo - @guilherme.henriques
- Isabela Vill de Aquino - @isabela.vill

## Instalação

2. Crie um ambiente virtual e ative-o:
```bash
python -m venv env
source env/bin/activate  # Linux/Mac
```

3. Instale as dependências:
```bash
pip install -r src/requirements.txt
```

## Uso

Execute os scripts de treinamento disponíveis:

```bash
cd src
python main.py
```

Os scripts de treinamento disponíveis são:
- `train_binary_classification.py` - Classificação binária (dataset MAGIC)
- `train_multiclass_classification.py` - Classificação multiclasse (dataset Iris)
- `train_regression.py` - Regressão (dataset California Housing)

## Arquitetura da API

A biblioteca está organizada no diretório `src/layertrons/` com os seguintes módulos:

### Módulos Principais

**`layers.py`**
- Implementa camadas de rede neural (ex: `Dense`)
- Métodos: `forward(X)`, `backward(dA)`, `update_params(lr)`
- Cada camada mantém pesos `W`, bias `b` e gradientes `dW`, `db`

**`activations.py`**
- Funções de ativação: `relu`, `sigmoid`, `tanh`, `softmax`, `linear`
- Cada ativação possui sua derivada correspondente

**`losses.py`**
- Funções de perda implementadas:
  - `mean_square_error` (MSE) - para regressão
  - `binary_cross_entropy` (BCE) - para classificação binária
- Cada perda possui sua derivada para backpropagation

**`optimizers.py`**
- `SGD` - Stochastic Gradient Descent (com momentum opcional)
- `Adam` - Adaptive Moment Estimation
- API: `optimizer.step(layers)` atualiza pesos usando gradientes calculados

**`models.py`**
- Classe `Model` que orquestra o treinamento
- Métodos principais:
  - `__init__(layers, loss, dloss, learning_rate, optimizer)` - inicialização
  - `compile(loss, loss_derivative, learning_rate)` - configuração
  - `fit(X, y, epochs, batch_size, problem_type)` - treinamento
  - `forward(X)` - forward pass (predição)

**`metrics.py`**
- Métricas para avaliação:
  - Classificação: `accuracy`, `precision`, `recall`, `f1_score`
  - Regressão: `mae`, `mse`, `rmse`, `r2_score`

**`weights.py`**
- Inicializadores de pesos: `xavier_uniform`, `xavier_normal`, `he_initialization`

### Fluxo de Uso

```python
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative

# 1. Criar camadas
model = Model(
    layers=[
        Dense(10, 64, activation="relu"),
        Dense(64, 32, activation="relu"),
        Dense(32, 1, activation="linear")
    ],
    loss=mean_square_error,
    dloss=mean_square_error_derivative
)

# 2. Treinar
model.fit(X_train, y_train, epochs=100, batch_size=32, problem_type="regression")

# 3. Predizer
predictions = model.predict(X_test)
```

## Limitações

- Suporta apenas redes totalmente conectadas (MLP com Dense)
- Datasets grandes podem ter desempenho lento
