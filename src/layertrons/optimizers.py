"""Otimizadores simples para a biblioteca Layertrons.

Implementa uma API mínima: cada otimizador tem um método `step(layers)` que
recebe a lista de camadas e aplica as atualizações usando os gradientes
calculados nas camadas (por exemplo layer.dW, layer.db).

Atualmente implementados:
- SGD (com momentum opcional)
- Adam
"""

import numpy as np
from typing import Dict, Tuple


class Optimizer:
    """Base class para otimizadores."""

    def step(self, layers: list) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """SGD simples com momentum opcional.

    Args:
        lr: learning rate
        momentum: coeficiente de momentum (0.0 = sem momentum)
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.0):
        self.lr = lr  # taxa de aprendizado
        self.momentum = momentum
        # map layer id -> (vW, vb)
        self._velocities: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def step(self, layers: list) -> None:
        for layer in layers:  # Verifica se a camada possui pesos e gradientes (dW e db)
            if not hasattr(layer, "W") or getattr(layer, "dW", None) is None:
                continue

            key = id(layer)
            dW = layer.dW
            db = layer.db

            if self.momentum and self.momentum > 0:
                vW, vb = self._velocities.get(
                    key, (np.zeros_like(layer.W), np.zeros_like(layer.b))
                )
                vW = self.momentum * vW + (1 - self.momentum) * dW
                vb = self.momentum * vb + (1 - self.momentum) * db
                layer.W -= self.lr * vW
                layer.b -= self.lr * vb
                self._velocities[key] = (vW, vb)
            else:
                layer.W -= self.lr * dW
                layer.b -= self.lr * db


class Adam(Optimizer):
    """Implementação básica do Adam.

    Mantém estado por camada (m e v para pesos e vieses) e aplica bias-correction.
    """

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        # map layer id -> (mW, vW, mb, vb)
        self._state: Dict[
            int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}

    def step(self, layers: list) -> None:
        self.t += 1
        for layer in layers:
            if not hasattr(layer, "W") or getattr(layer, "dW", None) is None:
                continue

            key = id(layer)
            dW = layer.dW
            db = layer.db

            if (
                key not in self._state
            ):  # Se o estado da camada não existir, inicializa as médias m e v
                mW = np.zeros_like(dW)
                vW = np.zeros_like(dW)
                mb = np.zeros_like(db)
                vb = np.zeros_like(db)
            else:
                mW, vW, mb, vb = self._state[key]

            # Update biased first moment estimate
            mW = self.beta1 * mW + (1 - self.beta1) * dW
            mb = self.beta1 * mb + (1 - self.beta1) * db

            # Update biased second raw moment estimate
            vW = self.beta2 * vW + (1 - self.beta2) * (dW**2)
            vb = self.beta2 * vb + (1 - self.beta2) * (db**2)

            # Compute bias-corrected first and second moment estimates
            mW_hat = mW / (1 - self.beta1**self.t)
            mb_hat = mb / (1 - self.beta1**self.t)
            vW_hat = vW / (1 - self.beta2**self.t)
            vb_hat = vb / (1 - self.beta2**self.t)

            # Update parameters
            layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
            layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)

            # Save state
            self._state[key] = (mW, vW, mb, vb)


# Arquivo para configuração dos otimizadores da rede neural
