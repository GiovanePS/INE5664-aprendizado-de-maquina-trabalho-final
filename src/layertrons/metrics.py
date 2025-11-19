import numpy as np

# Para regressão

# MSE
from .losses import mean_square_error

"""
MSE - Mean Squared Error
Média dos erros ao quadrado.

Penaliza erros grandes mais fortemente.
Quanto menor, melhor.
"""

# MAE
from .losses import mean_absolute_error

"""
MAE - Mean Absolute Error
Média dos erros absolutos.

Erro médio em unidades dos dados.
Quanto menor, melhor.
"""

# RMSE
from .losses import root_mean_square_error

"""
RMSE - Root Mean Squared Error
Raiz quadrada do MSE.

Erro médio na mesma escala dos dados.
Quanto menor, melhor.
"""


# R² (R quadrado)
def r2_score(y_true, y_pred):
    """
    R² - Coefficient of Determination
    Mede quanto da variância dos dados é explicada pelo modelo.

    - R² = 1.0: modelo perfeito
    - R² = 0.0: modelo não melhor que a média
    - R² < 0.0: modelo pior que a média
    """
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)

    sums_total = 0
    for yt in y_true:
        sums_total += (yt - np.mean(y_true)) ** 2

    sums_residual = 0
    for yt, yp in zip(y_true, y_pred):
        sums_residual += (yt - yp) ** 2

    if sums_total == 0:
        return 0.0

    r2 = 1 - (sums_residual / sums_total)
    return float(r2)


# Para Classificação Binária


def binary_accuracy(y_true, y_pred, threshold=0.5):
    """
    Acurácia para classificação binária.

    Acurácia = [0.0, 1.0]
    """
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)
    predictions = (y_pred >= threshold).astype(int)

    correct_predictions = np.sum(predictions == y_true)
    accuracy = correct_predictions / len(y_true)
    return float(accuracy)


def binary_precision(y_true, y_pred, threshold=0.5):
    """
    Precisão para classificação binária.
    Mede: dos exemplos preditos como positivos, quantos são realmente positivos?

    Precision = TP / (TP + FP)
    """
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)
    predictions = (y_pred >= threshold).astype(int)

    true_positives = 0
    for pred, true in zip(predictions, y_true):
        if pred == 1 and true == 1:
            true_positives += 1

    false_positives = 0
    for pred, true in zip(predictions, y_true):
        if pred == 1 and true == 0:
            false_positives += 1

    if (true_positives + false_positives) == 0:
        return 0.0

    precision = true_positives / (true_positives + false_positives)
    return float(precision)


def binary_recall(y_true, y_pred, threshold=0.5):
    """
    Recall (Revocação/Sensibilidade) para classificação binária.
    Mede: dos exemplos realmente positivos, quantos foram identificados?

    Recall = TP / (TP + FN)
    """
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)
    predictions = (y_pred >= threshold).astype(int)

    true_positives = 0
    for pred, true in zip(predictions, y_true):
        if pred == 1 and true == 1:
            true_positives += 1

    false_negatives = 0
    for pred, true in zip(predictions, y_true):
        if pred == 0 and true == 1:
            false_negatives += 1

    if (true_positives + false_negatives) == 0:
        return 0.0

    recall = true_positives / (true_positives + false_negatives)
    return float(recall)


def binary_f1_score(y_true, y_pred, threshold=0.5):
    """
    F1-Score para classificação binária.
    Média harmônica entre precisão e recall.

    F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    precision = binary_precision(y_true, y_pred, threshold)
    recall = binary_recall(y_true, y_pred, threshold)

    if (precision + recall) == 0:
        return 0.0

    f1 = 2 * (precision * recall) / (precision + recall)
    return float(f1)


def calculate_metrics(y_true, y_pred, problem_type):
    """
    Calcula métricas apropriadas baseado no tipo de problema.

    Args:
        y_true: Labels verdadeiros
        y_pred: Predições do modelo
        problem_type: 'binary', 'multiclass', 'regression'

    Returns:
        dict com as métricas calculadas
    """
    metrics = {}

    if problem_type == "binary":
        metrics["accuracy"] = binary_accuracy(y_true, y_pred)
        metrics["precision"] = binary_precision(y_true, y_pred)
        metrics["recall"] = binary_recall(y_true, y_pred)
        metrics["f1_score"] = binary_f1_score(y_true, y_pred)
    elif problem_type == "multiclass":
        # Multiclass metrics (macro-averaged precision/recall/f1 + accuracy)
        y_true_arr = np.array(y_true).reshape(-1)
        y_pred_arr = np.array(y_pred).reshape(-1)

        # Accuracy
        metrics["accuracy"] = float(np.mean(y_true_arr == y_pred_arr))

        # Compute per-class precision/recall/f1 (macro average)
        labels = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
        precisions = []
        recalls = []
        f1s = []
        for lbl in labels:
            tp = int(np.sum((y_pred_arr == lbl) & (y_true_arr == lbl)))
            fp = int(np.sum((y_pred_arr == lbl) & (y_true_arr != lbl)))
            fn = int(np.sum((y_pred_arr != lbl) & (y_true_arr == lbl)))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        # Macro averages
        metrics["precision"] = (
            float(np.mean(precisions)) if len(precisions) > 0 else 0.0
        )
        metrics["recall"] = float(np.mean(recalls)) if len(recalls) > 0 else 0.0
        metrics["f1_score"] = float(np.mean(f1s)) if len(f1s) > 0 else 0.0
    elif problem_type == "regression":
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["mse"] = mean_square_error(y_true, y_pred)
        metrics["rmse"] = root_mean_square_error(y_true, y_pred)
        metrics["r2"] = r2_score(y_true, y_pred)
    else:
        raise ValueError(
            "Tipo de problema desconhecido. Use 'binary', 'multiclass' ou 'regression'."
        )
    return metrics
