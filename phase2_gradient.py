"""
Phase 2 : Descente de gradient a la main, courbe de loss par epoch

On reprend le neurone unique de la Phase 1 et on ajoute :
  - une boucle d'entrainement (50 epochs)
  - le calcul des gradients via la forme simplifiee BCE + sigmoid
  - la mise a jour des poids
  - le trace de la courbe de loss
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


X = np.array([[0.2, 0.1], [0.8, 0.9], [0.3, 0.7], [0.9, 0.2]])
y = np.array([0, 1, 1, 0])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def train(X, y, learning_rate=0.1, n_epochs=50, seed=42, verbose=True):
    np.random.seed(seed)
    w = np.random.randn(2) * 0.01
    b = 0.0
    losses = []

    for epoch in range(n_epochs):
        # Forward
        z = np.dot(X, w) + b
        y_pred = sigmoid(z)

        # Loss
        loss = compute_loss(y, y_pred)
        losses.append(loss)

        # Backprop (forme simplifiee sigmoid + BCE)
        error = y_pred - y
        dw = np.dot(X.T, error) / len(y)
        db = np.mean(error)

        # Update
        w -= learning_rate * dw
        b -= learning_rate * db

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | w: {w.round(3)} | b: {b:.3f}")

    return w, b, losses


if __name__ == "__main__":
    w, b, losses = train(X, y, learning_rate=0.1, n_epochs=50)

    plt.figure(figsize=(8, 4))
    plt.plot(losses, color="steelblue", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss BCE")
    plt.title("Phase 2 - Convergence du neurone unique")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("phase2_loss_curve.png", dpi=100, bbox_inches="tight")
    print(f"\nCourbe sauvegardee : phase2_loss_curve.png")
    print(f"Loss finale : {losses[-1]:.4f}")
