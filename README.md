# Trabalho Final - INE5664 Aprendizado de Máquina

## Integrantes:
- **Giovane Pimentel de Sousa** - 22202685 - @giovane.sousa
- **Guilherme Henriques do Carmo** - 22201630 - @guilherme.henriques
- **Isabela Vill de Aquino** - 22201632 - @isabela.vill

## Instruções de instalação:
1. Clonar o repositório e entrar no diretório do projeto:

    ```bash
    git clone <link-do-repositorio>
    cd <diretorio-do-projeto>
    ```

2. Instalar dependências:

    ```bash
    pip install -r requirements.txt
    ```

3. Executar treinamento:

    ```bash
    python main.py
    ```

## Descrição da API:
Este projeto visa a criação de uma biblioteca Python para implementação de Redes Neurais Multicamadas (MLP), onde foi abordada a construção de redes neurais de forma manual, sem o uso de frameworks como TensorFlow, PyTorch ou Scikit-learn. A biblioteca permite o treinamento de modelos de redes neurais para tarefas de regressão, classificação binária e classificação multiclasse.

A implementação inclui as funcionalidades básicas de redes neurais, como:
- **Feedforward**: para propagação dos dados na rede.
- **Backpropagation**: para o cálculo dos gradientes.
- **Gradiente Descendente**: para otimização e atualização dos pesos e vieses.
- **Inicialização de pesos e vieses**.
- Implementação de diferentes **funções de ativação** e **funções de custo**:
  - **Funções de ativação**: 6 funções de ativação, incluindo ReLU, Sigmoid, Tanh, Softmax, e outras.
  - **Funções de custo**: pelo menos 2 funções de custo implementadas, como Erro Quadrático Médio (MSE).
  
- **Algoritmos de treinamento**:
  - Feedforward
  - Backpropagation
  - Gradiente Descendente
