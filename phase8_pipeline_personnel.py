"""
Phase 8 : Pipeline complet sur un dataset reel - Breast Cancer

Comparaison NumPy from-scratch vs Keras sur un probleme de classification
binaire reel (diagnostic de cancer du sein) :
  - 569 exemples, 30 features
  - Architecture : 30 -> 16 -> 8 -> 1 (sigmoid)
  - Normalisation : StandardScaler
  - Metriques : accuracy, loss

Pre-requis : pip install scikit-learn tensorflow
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time


# ------------------------------------------------------------
# 1. Chargement et preprocessing
# ------------------------------------------------------------
data = load_breast_cancer()
X, y = data.data, data.target.astype(float)
print(f"Shape X : {X.shape} | Classes : {np.unique(y)}")
print(f"Features : {len(data.feature_names)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# IMPORTANT : fit sur train uniquement, transform sur les deux
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ------------------------------------------------------------
# 2. Pipeline NumPy from scratch : 30 -> 16 -> 8 -> 1
# ------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


def bce(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train_numpy(X, y, X_te, y_te, n_epochs=200, lr=0.05, seed=42):
    np.random.seed(seed)
    n_features = X.shape[1]
    # He initialization (adaptee a ReLU)
    W1 = np.random.randn(n_features, 16) * np.sqrt(2 / n_features)
    b1 = np.zeros(16)
    W2 = np.random.randn(16, 8) * np.sqrt(2 / 16)
    b2 = np.zeros(8)
    W3 = np.random.randn(8, 1) * np.sqrt(2 / 8)
    b3 = np.zeros(1)

    losses = []
    n = len(y)
    for epoch in range(n_epochs):
        # Forward
        z1 = X @ W1 + b1; a1 = relu(z1)
        z2 = a1 @ W2 + b2; a2 = relu(z2)
        z3 = a2 @ W3 + b3; y_pred = sigmoid(z3).flatten()

        loss = bce(y, y_pred)
        losses.append(loss)

        # Backprop
        err3 = (y_pred - y).reshape(-1, 1)
        dW3 = a2.T @ err3 / n; db3 = err3.mean(axis=0)

        err2 = (err3 @ W3.T) * relu_grad(z2)
        dW2 = a1.T @ err2 / n; db2 = err2.mean(axis=0)

        err1 = (err2 @ W2.T) * relu_grad(z1)
        dW1 = X.T @ err1 / n; db1 = err1.mean(axis=0)

        # Update
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
        W3 -= lr * dW3; b3 -= lr * db3

    # Eval test
    a1 = relu(X_te @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    y_pred_te = sigmoid(a2 @ W3 + b3).flatten()
    test_acc = np.mean((y_pred_te > 0.5) == y_te)
    test_loss = bce(y_te, y_pred_te)
    return losses, test_acc, test_loss


print("\n--- Pipeline NumPy from-scratch ---")
start = time.time()
np_losses, np_test_acc, np_test_loss = train_numpy(X_train, y_train, X_test, y_test)
np_elapsed = time.time() - start
print(f"Loss finale (train) : {np_losses[-1]:.4f}")
print(f"Test accuracy       : {np_test_acc:.4f}")
print(f"Test loss           : {np_test_loss:.4f}")
print(f"Temps               : {np_elapsed:.2f}s")


# ------------------------------------------------------------
# 3. Pipeline Keras (meme architecture)
# ------------------------------------------------------------
print("\n--- Pipeline Keras ---")
tf.random.set_seed(42)
model = keras.Sequential([
    keras.layers.Input(shape=(X_train.shape[1],)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

start = time.time()
hist = model.fit(X_train, y_train, epochs=50, batch_size=32,
                 validation_split=0.1, verbose=0)
keras_elapsed = time.time() - start
keras_test_loss, keras_test_acc = model.evaluate(X_test, y_test, verbose=0)

print(f"Loss finale (train) : {hist.history['loss'][-1]:.4f}")
print(f"Test accuracy       : {keras_test_acc:.4f}")
print(f"Test loss           : {keras_test_loss:.4f}")
print(f"Temps               : {keras_elapsed:.2f}s")


# ------------------------------------------------------------
# 4. Comparaison
# ------------------------------------------------------------
print("\n=== COMPARAISON NUMPY vs KERAS (Breast Cancer) ===")
print(f"{'Approche':22s} | {'Test accuracy':14s} | {'Test loss':10s} | {'Temps (s)':10s}")
print("-" * 70)
print(f"{'NumPy from-scratch':22s} | {np_test_acc:14.4f} | {np_test_loss:10.4f} | {np_elapsed:10.2f}")
print(f"{'Keras':22s} | {keras_test_acc:14.4f} | {keras_test_loss:10.4f} | {keras_elapsed:10.2f}")
print(f"\nGain Keras vs NumPy : {(keras_test_acc - np_test_acc) * 100:+.2f} points de %")

# Graphe : courbes de loss + barplot accuracy
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(np_losses, label="NumPy", linewidth=2)
axes[0].plot(hist.history["loss"], label="Keras (train)", linewidth=2)
axes[0].plot(hist.history["val_loss"], label="Keras (val)", linewidth=2, linestyle="--")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].set_title("Courbes de loss - Breast Cancer")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].bar(["NumPy", "Keras"], [np_test_acc, keras_test_acc],
            color=["steelblue", "darkorange"])
axes[1].set_ylim(0.85, 1.0)
axes[1].set_ylabel("Test accuracy")
axes[1].set_title("Accuracy finale")
for i, v in enumerate([np_test_acc, keras_test_acc]):
    axes[1].text(i, v + 0.003, f"{v:.4f}", ha="center", fontweight="bold")
axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("phase8_comparaison.png", dpi=100, bbox_inches="tight")
print("\nFigure : phase8_comparaison.png")
