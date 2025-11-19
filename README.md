# Trabalho Final - INE5664 Aprendizado de Máquina

  ## Visão geral

  Este repositório contém uma implementação didática de redes neurais (MLP) escrita em Python puro. O objetivo é demonstrar os blocos fundamentais (camadas, ativações, perdas, otimização, forward/backward) sem depender de frameworks como TensorFlow ou PyTorch.

  Conteúdo principal:

  - `src/layertrons/` — biblioteca principal (camadas, ativações, perdas, otimizadores, modelo, utilitários).
  - `src/train_*.py` — scripts de exemplo para treinar modelos (regressão, classificação binária e multiclasse).
  - `src/api_example.py` — pequenos testes/smoke-tests das operações básicas.
  - `src/optimizer_demo.py` — demonstração comparando SGD e Adam em um toy problem.
  - `datasets/` — datasets usados pelos scripts (nem sempre obrigatórios; os scripts fazem fallback para dados sintéticos quando necessário).

  ## Instalação

  Recomendado: crie um ambiente virtual e instale as dependências listadas.

  ```bash
  python -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```

  Se preferir, instale manualmente as dependências mínimas:

  ```bash
  pip install numpy pandas
  ```

  ## Como executar os exemplos

  - Treinar todos os exemplos (sequencial):

  ```bash
  python src/main.py
  ```

  - Treinar apenas classificação binária:

  ```bash
  python src/train_binary_classification.py
  ```

  - Treinar apenas regressão:

  ```bash
  python src/train_regression.py
  ```

  - Treinar classificação multiclasse:

  ```bash
  python src/train_multiclass_classification.py
  ```

  Observação: se os datasets esperados não estiverem em `datasets/`, os scripts costumam criar um pequeno dataset sintético para smoke-tests.

  ## Arquitetura da API (resumo)

  O núcleo da biblioteca fica em `src/layertrons/`. Principais componentes:

  - `layers.py` — implementação das camadas (por exemplo `Dense`). Cada camada expõe métodos: `forward(X)`, `backward(dA)` e normalmente campos `W`, `b`, `dW`, `db`. Algumas camadas também implementam `update_params(lr)`.
  - `activations.py` — funções de ativação (sigmoid, relu, tanh, softmax, linear, etc.) e suas derivadas. As camadas chamam essas funções internamente.
  - `losses.py` — funções de perda: MSE e Binary Cross-Entropy (BCE) com derivada (a biblioteca pode crescer para incluir cross-entropy multiclass estável em logits).
  - `optimizers.py` — otimizadores: `SGD` (opcional com momentum) e `Adam`. A API do otimizador implementa `step(layers)` — recebe a lista de camadas e atualiza `W`/`b` usando `dW`/`db` calculados pelo backprop.
  - `models.py` — classe `Model` que orquestra o fluxo de treino:
    - **init**(layers, loss, dloss, learning_rate=..., optimizer=None)
    - compile(loss, loss_derivative, learning_rate)
    - fit(X, y, problem_type, epochs=..., batch_size=..., verbose=...)
      - executa treino em mini-batches, calcula perda, executa backprop e atualiza parâmetros
      - retorna `history` com chaves `loss` e `metrics` (lista por época)
      - durante `fit` grava snapshots: `model._initial_weights` e `model._last_weights`
    - predict(X), predict_proba(X), predict_classes(X)
    - evaluate(X, y, problem_type) — retorna métricas por tipo de problema

  ### Fluxo de treino (exemplificado)

  1. Construir arquitetura de camadas: por exemplo `Dense(input_dim, output_dim, activation='sigmoid')`.
  2. Instanciar `Model` com a(s) camada(s) e as funções de perda (loss e sua derivada).
  3. Opcional: associar otimizador com `model.optimizer = SGD(lr=...)` ou `Adam(...)`.
  4. Chamar `model.fit(X, y, problem_type='binary', epochs=50, batch_size=32)`.
  5. Avaliar com `model.evaluate(X_test, y_test, problem_type='binary')` ou via `layertrons.utils.evaluate_on_split`.

  ## API: detalhes úteis

  - Camada `Dense` (em `layertrons.layers`) — assinatura típica: `Dense(in_features, out_features, activation='relu', w_init='xavier')`.
  - Ativações aceitas: nomes como `'sigmoid'`, `'relu'`, `'tanh'`, `'softmax'`, `'linear'`.
  - Perdas disponíveis: `mean_square_error`, `mean_square_error_derivative`, `binary_cross_entropy`, `binary_cross_entropy_derivative` (veja `src/layertrons/losses.py`).
  - Otimizadores: `SGD(lr, momentum=0.0)` e `Adam(lr, beta1, beta2, eps)` — passe a instância em `model.optimizer` antes do `fit`.

  Exemplo mínimo (script):

  ```python
  from layertrons.layers import Dense
  from layertrons.models import Model
  from layertrons.losses import binary_cross_entropy, binary_cross_entropy_derivative
  from layertrons.optimizers import SGD

  model = Model(Dense(10, 1, activation='sigmoid'), binary_cross_entropy, binary_cross_entropy_derivative)
  model.optimizer = SGD(lr=0.01)
  history = model.fit(X_train, y_train, problem_type='binary', epochs=50, batch_size=32)
  metrics = model.evaluate(X_test, y_test, problem_type='binary')
  print(metrics)
  ```

  ## Checkpointing e seleção de melhores pesos

  - `fit` salva um snapshot inicial (`model._initial_weights`) e um snapshot final (`model._last_weights`).
  - Para escolher pesos de uma época intermediária (ex.: melhor validação), a opção mais direta é implementar checkpoints dentro de `fit` (salvando `get_weights()` quando a métrica de validação melhorar). Se desejar, eu posso adicionar essa funcionalidade automática (checkpoint por época com argumento `checkpoint_on='val_loss'` ou similar).

  ## Datasets

  - Os scripts procuram dados em `datasets/`. Se o dataset não for encontrado, o script cria um dataset sintético para permitir smoke-tests rápidos.

  ## Desenvolvimento e testes

  - Para rodar os exemplos localmente, siga o passo de instalação e execute os scripts `src/*.py`.
  - Recomendo adicionar um conjunto de testes unitários (pytest) cobrindo: forward/backward de `Dense`, perdas (MSE/BCE), um passo de `Model.fit` em dados sintéticos e o utilitário `evaluate_on_split`.

  ## Próximos passos sugeridos

  - Salvar checkpoints por época e restaurar o melhor modelo (por validação).
  - Adicionar cross-entropy multiclass (logits-stable) em `losses.py`.
  - Melhorar a API `Model` com `fit(..., validation_split=..., callbacks=[...])` e `predict_proba(..., batch_size=...)`.
  - Escrever testes unitários e um CI simples (GitHub Actions).

  ## Contato / Contribuição

  Pull requests e issues são bem-vindos. Se for contribuir, siga o estilo do código existente e adicione testes para novas funcionalidades.

  ***

  Pequenas notas: este é um projeto didático; muitas simplificações são intencionais para facilitar a leitura e aprendizagem.
