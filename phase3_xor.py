"""
Phase 3 : XOR avec un reseau 2-2-1

Le probleme XOR n'est PAS lineairement separable :
    (0,0) -> 0   (1,1) -> 0
    (0,1) -> 1   (1,0) -> 1

Un neurone unique ne peut pas le resoudre. On ajoute une couche cachee
de 2 neurones (architecture 2-2-1) et on implemente la backpropagation
complete via la chain rule.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([0, 1, 1, 0])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_loss_bce(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# ------------------------------------------------------------
# Initialisation : architecture 2-2-1
# ------------------------------------------------------------
np.random.seed(3)  # seed 3 evite un minimum local commun de XOR avec 2-2-1
W1 = np.random.randn(2, 2) * 1.0    # couche cachee : 2 entrees -> 2 neurones
b1 = np.zeros(2)
W2 = np.random.randn(2, 1) * 1.0    # sortie : 2 -> 1
b2 = np.zeros(1)

learning_rate = 0.5
n_epochs = 10000
losses = []

# ------------------------------------------------------------
# Boucle d'entrainement
# ------------------------------------------------------------
for epoch in range(n_epochs):
    # Forward
    z1 = X_xor @ W1 + b1
    a1 = sigmoid(z1)              # shape (4, 2)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)              # shape (4, 1)
    y_pred = a2.flatten()

    loss = compute_loss_bce(y_xor, y_pred)
    losses.append(loss)

    # Backprop couche 2 (forme simplifiee sigmoid + BCE)
    error2 = (y_pred - y_xor).reshape(-1, 1)         # (4, 1)
    dW2 = a1.T @ error2 / len(y_xor)
    db2 = error2.mean(axis=0)

    # Backprop couche 1 (chain rule : sigmoid'(z1) = a1 * (1-a1))
    error1 = (error2 @ W2.T) * a1 * (1 - a1)         # (4, 2)
    dW1 = X_xor.T @ error1 / len(y_xor)
    db1 = error1.mean(axis=0)

    # Mise a jour
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 2000 == 0:
        acc = np.mean((y_pred > 0.5) == y_xor)
        print(f"Epoch {epoch:5d} | Loss: {loss:.4f} | Accuracy: {acc:.2%}")

# ------------------------------------------------------------
# Frontiere de decision
# ------------------------------------------------------------
xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
a1g = sigmoid(grid @ W1 + b1)
a2g = sigmoid(a1g @ W2 + b2).reshape(xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].contourf(xx, yy, a2g, alpha=0.5, cmap="RdBu")
axes[0].contour(xx, yy, a2g, levels=[0.5], colors="black", linewidths=2)
axes[0].scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor, s=200, cmap="RdBu",
                edgecolors="k", linewidths=2)
axes[0].set_title("XOR - Frontiere de decision (reseau 2-2-1)")
axes[0].set_xlabel("x1"); axes[0].set_ylabel("x2")

axes[1].plot(losses, color="steelblue")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss BCE")
axes[1].set_title("Convergence XOR")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("phase3_xor_boundary.png", dpi=100, bbox_inches="tight")

print(f"\nLoss finale     : {losses[-1]:.4f}")
print(f"Accuracy finale : {np.mean((y_pred > 0.5) == y_xor):.2%}")
print(f"Figure          : phase3_xor_boundary.png")
