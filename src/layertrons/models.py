# Talvez seja uma boa tratar os modelos como classes.
# Cada modelo teria métodos como fit, predict, evaluate, etc.
# No Pytorch, é mais ou menos assim que funciona. Por exemplo: torch.nn.Sequential

import numpy as np
from numpy.typing import NDArray
from layertrons.metrics import calculate_metrics
from layertrons.activations import softmax
from layertrons.losses import binary_cross_entropy, binary_cross_entropy_derivative


class ModelLayerPerceptron:
    def __init__(self):
        pass

    def forward(self, X):
        raise NotImplementedError

    def backward(self, dLoss):
        raise NotImplementedError


class Model(ModelLayerPerceptron):
    def __init__(self, layers, loss, dloss, learning_rate=0.01, optimizer=None):
        """Initialize the model parameters, like weights and biases, layers, loss, etc."""
        # Accept either a single layer or a list of layers
        self.layers: list = layers if isinstance(layers, list) else [layers]
        self.loss_fn = loss
        self.loss_derivative = dloss
        self.lr = learning_rate
        # optimizer can be an instance of an Optimizer (e.g., SGD, Adam) or None
        self.optimizer = optimizer

    # Define loss e otimizador
    def compile(self, loss, loss_derivative, learning_rate=0.01):
        self.loss_fn = loss
        self.loss_derivative = loss_derivative
        self.lr = learning_rate
        # preserve compatibility: compile may be used to update learning rate only
        # optimizer can be set directly on the model (self.optimizer)

    # Forward geral (todas as camadas)
    def forward(self, X):
        # print("Input recebido:", X.shape)
        for layer in self.layers:
            X = layer.forward(X)
        # print("Output final (y_pred):", X.shape)

        return X

    # Backward geral (todas as camadas)
    def backward(self, dLoss):
        grad = dLoss
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    # Atualiza todos os pesos
    def update_weights(self):
        # If an optimizer object is provided, delegate the weight update to it
        if self.optimizer is not None and hasattr(self.optimizer, "step"):
            # optimizer.step will iterate over layers and apply updates using layer.dW / layer.db
            self.optimizer.step(self.layers)
            return

        # Fallback: each layer performs its own parameter update (SGD-style)
        for layer in self.layers:
            if hasattr(layer, "update_params"):
                layer.update_params(self.lr)

    # loop de treino

    def fit(self, X, y, problem_type, epochs=100, batch_size=32, verbose=1):
        """
        Train the model on the given dataset.

        Args:
            X: Features (numpy array)
            y: Labels/Targets (numpy array or pandas Series)
            epochs: Number of training epochs
            batch_size: Size of mini-batches
            problem_type: 'binary', 'multiclass', 'regression', or None (auto-detect)
        """
        m = X.shape[0]

        history = {"loss": []}
        # also record metrics per epoch
        history["metrics"] = []

        for epoch in range(epochs):
            permutation = np.random.permutation(m)
            X_shuffled = X[permutation]
            y_shuffled = (
                y.values[permutation] if hasattr(y, "values") else y[permutation]
            )

            epoch_loss = 0
            all_predictions = []
            all_labels = []

            # Mini-batches
            num_batches = int(np.ceil(m / batch_size))
            for batch_idx, i in enumerate(range(0, m, batch_size)):
                X_batch = X_shuffled[i : i + batch_size]
                y_batch = y_shuffled[i : i + batch_size]

                # Forward
                y_pred = self.forward(X_batch)

                # Coleta labels (flatten para 1D)
                all_labels.extend(
                    y_batch.flatten() if hasattr(y_batch, "flatten") else y_batch
                )

                # Formata e coleta previsões para cálculo de métricas
                # Suporta: regression (valores contínuos), binary (1 saída com sigmoid ou 2 saídas com logits/softmax)
                y_pred_arr = np.array(y_pred)
                if problem_type == "regression":
                    preds = y_pred_arr.flatten()
                else:
                    # classificação
                    if y_pred_arr.ndim == 2 and y_pred_arr.shape[1] > 1:
                        # Probabilidades por classe -> pega argmax
                        preds = np.argmax(y_pred_arr, axis=1)
                    else:
                        # Saída única (sigmoid) -> threshold 0.5
                        preds = (y_pred_arr.flatten() >= 0.5).astype(int)

                # Append predictions to the global list used by metrics
                all_predictions.extend(preds.tolist())

                # Loss (por batch)
                loss = self.loss_fn(y_batch, y_pred)
                epoch_loss += loss

                # Se verbose >=2, imprime progresso por batch (limitando saída se desejar)
                if verbose >= 2:
                    # imprimir apenas as primeiras 99 iterações quando houver muitos batches
                    if batch_idx < 99:
                        print(
                            f"Epoch {epoch + 1}/{epochs} - Batch {batch_idx + 1}/{num_batches} - Batch Loss: {loss:.6f}"
                        )

                # Backward (por batch)
                dLoss = self.loss_derivative(y_batch, y_pred)
                self.backward(dLoss)

                # Atualiza pesos (por batch)
                self.update_weights()

            # Métricas da época
            metrics = calculate_metrics(all_labels, all_predictions, problem_type)

            # Média da perda da época
            epoch_loss /= num_batches  # Calcula a média da perda por época

            # Salvar histórico de perda e métricas por época
            history["loss"].append(epoch_loss)
            history["metrics"].append(metrics)

            # Formatar output baseado no tipo de problema
            if problem_type == "regression":
                print(
                    f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f} - "
                    f"MAE: {metrics.get('mae', 0):.4f} - "
                    f"RMSE: {metrics.get('rmse', 0):.4f} - "
                    f"R²: {metrics.get('r2', 0):.4f}"
                )
            else:  # Classificação binária
                print(
                    f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f} - "
                    f"Acc: {metrics.get('accuracy', 0):.4f} - "
                    f"Prec: {metrics.get('precision', 0):.4f} - "
                    f"Rec: {metrics.get('recall', 0):.4f} - "
                    f"F1: {metrics.get('f1_score', 0):.4f}"
                )

        # Retorna o histórico contendo perdas e métricas por época
        return history

    def predict(self, X: list[list[float]] | NDArray) -> list[float]:
        """Make predictions using the trained model."""
        return self.forward(X)

    def predict_proba(self, X: list[list[float]] | NDArray) -> NDArray:
        """Return probabilities for classification tasks.
        - If output has shape (n, C) with C>1 -> apply softmax to get class probabilities
        - If output has shape (n, 1) -> assume binary probability (sigmoid was applied in last layer)
        """
        out = np.array(self.predict(X))
        if out.ndim == 1:
            out = out.reshape(-1, 1)

        if out.shape[1] > 1:
            return softmax(out)
        return out

    def predict_classes(self, X: list[list[float]] | NDArray) -> NDArray:
        proba = self.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return np.argmax(proba, axis=1)
        return (proba.ravel() >= 0.5).astype(int)

    def evaluate(
        self, X: list[list[float]], y: list[float], problem_type: str = "regression"
    ) -> dict:
        """Evaluate dataset and return metrics dict.

        Args:
            X: features
            y: labels/targets
            problem_type: 'regression', 'binary' or 'multiclass'
        """
        X = np.array(X)
        y = np.array(y)
        if problem_type == "regression":
            y_pred = np.array(self.predict(X)).ravel()
        elif problem_type in ("binary", "multiclass"):
            y_pred = self.predict_classes(X)
        else:
            raise ValueError(f"Unknown problem_type: {problem_type}")

        return calculate_metrics(y, y_pred, problem_type=problem_type)
