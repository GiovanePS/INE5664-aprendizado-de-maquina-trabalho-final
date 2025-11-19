import os
import numpy as np
import pandas as pd

from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.activations import softmax
from layertrons.optimizers import Adam


def categorical_cross_entropy(y_true, y_pred_logits):
    """Compute categorical cross-entropy loss given integer labels or one-hot y_true.

    y_true: shape (n,) with integer class labels OR (n, n_classes) one-hot
    y_pred_logits: shape (n, n_classes) raw logits
    """
    y_pred = softmax(np.array(y_pred_logits))
    y_true_arr = np.array(y_true)
    if y_true_arr.ndim == 1 or (y_true_arr.ndim == 2 and y_true_arr.shape[1] == 1):
        # integer labels
        labels = y_true_arr.flatten().astype(int)
        n_classes = y_pred.shape[1]
        y_onehot = np.zeros_like(y_pred)
        y_onehot[np.arange(len(labels)), labels] = 1
    else:
        y_onehot = y_true_arr

    # numerically stable log
    log_preds = np.log(np.clip(y_pred, 1e-15, 1.0))
    loss = -np.mean(np.sum(y_onehot * log_preds, axis=1))
    return float(loss)


def categorical_cross_entropy_derivative(y_true, y_pred_logits):
    """Derivative dL/dz for logits z (softmax + cross-entropy): (softmax(z) - y_onehot)/n"""
    y_pred = softmax(np.array(y_pred_logits))
    y_true_arr = np.array(y_true)
    if y_true_arr.ndim == 1 or (y_true_arr.ndim == 2 and y_true_arr.shape[1] == 1):
        labels = y_true_arr.flatten().astype(int)
        n_classes = y_pred.shape[1]
        y_onehot = np.zeros_like(y_pred)
        y_onehot[np.arange(len(labels)), labels] = 1
    else:
        y_onehot = y_true_arr

    n = y_pred.shape[0]
    return (y_pred - y_onehot) / n


def train_multiclass_classification():
    # Load housing dataset and create multiclass target by binning median_house_value
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    df = pd.read_csv("datasets/housing.csv", encoding="ISO-8859-1")

    # Create categorical target by quantile bins (4 classes by default)
    # Remove rows with missing target if any
    df = df.dropna(subset=["median_house_value"])
    n_classes = 4
    # use qcut to create roughly balanced classes
    df["price_cat"] = pd.qcut(
        df["median_house_value"], q=n_classes, labels=False, duplicates="drop"
    )

    # One-hot encode categorical feature(s)
    if "ocean_proximity" in df.columns:
        df = pd.get_dummies(df, columns=["ocean_proximity"])

    # Features and labels
    X = df.drop(["median_house_value", "price_cat"], axis=1)
    y = df["price_cat"].astype(int)

    # Keep numeric columns only and fill missing values
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X_num = X[numeric_cols].fillna(X[numeric_cols].mean())

    # Remove constant columns
    X_num = X_num.loc[:, X_num.nunique() > 1]

    # Min-max normalize manually (on numeric dataframe)
    X_min = X_num.min()
    X_max = X_num.max()
    denom = X_max - X_min
    denom[denom == 0] = 1.0
    X_scaled = ((X_num - X_min) / denom).values

    n_features = X_scaled.shape[1]

    # Build model suitable for multiclass classification
    model = Model(
        layers=[
            Dense(n_features, 64, activation="relu", initializer="xavier_uniform"),
            Dense(64, 32, activation="relu", initializer="xavier_uniform"),
            Dense(32, n_classes, activation="linear", initializer="xavier_uniform"),
        ],
        loss=categorical_cross_entropy,
        dloss=categorical_cross_entropy_derivative,
        optimizer=Adam(lr=0.01),
    )

    # Evaluate before training
    logits0 = model.predict(X_scaled)
    preds0 = np.argmax(logits0, axis=1)
    acc0 = np.mean(preds0 == y.values)
    print(f"Initial accuracy: {acc0:.4f}")

    # Train
    model.fit(X_scaled, y.values, problem_type="multiclass", epochs=30, batch_size=32)

    # Evaluate after training
    logits1 = model.predict(X_scaled)
    preds1 = np.argmax(logits1, axis=1)
    acc1 = np.mean(preds1 == y.values)
    print(f"Final accuracy: {acc1:.4f}")


if __name__ == "__main__":
    train_multiclass_classification()
# Arquivo para o treinamento de um modelo de classificação multiclasse usando a biblioteca Layertrons.
