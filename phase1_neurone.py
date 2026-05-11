"""
Phase 1 : Neurone unique - forward pass et calcul d'erreur (BCE)

Objectif : coder un neurone unique qui prend un point 2D et predit
une probabilite d'appartenir a la classe 1. Pas encore d'entrainement :
les poids sont fixes a la main, on observe juste les sorties.
"""

import numpy as np

# ------------------------------------------------------------
# 1. Dataset jouet : 4 points 2D, 2 classes
# ------------------------------------------------------------
X = np.array([
    [0.2, 0.1],
    [0.8, 0.9],
    [0.3, 0.7],
    [0.9, 0.2],
])
y = np.array([0, 1, 1, 0])


# ------------------------------------------------------------
# 2. Fonctions de base
# ------------------------------------------------------------
def sigmoid(x):
    """Ecrase n'importe quel reel dans ]0, 1[."""
    return 1 / (1 + np.exp(-x))


def forward(X, w, b):
    """Forward pass du neurone : z = X @ w + b puis sigmoid(z)."""
    z = np.dot(X, w) + b
    return sigmoid(z)


def compute_loss(y_true, y_pred):
    """Binary Cross-Entropy. Clip pour eviter log(0)."""
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# ------------------------------------------------------------
# 3. Test avec des poids fixes (pas d'entrainement ici)
# ------------------------------------------------------------
if __name__ == "__main__":
    w = np.array([0.5, -0.3])
    b = 0.1

    y_pred = forward(X, w, b)
    loss = compute_loss(y, y_pred)

    print(f"Predictions : {y_pred.round(3)}")
    print(f"Etiquettes  : {y}")
    print(f"Loss BCE    : {loss:.4f}")

    print("\n--- Cas limite : entrees nulles ---")
    X_zero = np.zeros((4, 2))
    print(f"Predictions : {forward(X_zero, w, b).round(3)}  (= sigmoid(b) partout)")

    print("\n--- Cas adversarial : poids nuls ---")
    print(f"Predictions : {forward(X, np.zeros(2), 0).round(3)}  (= 0.5, pire init possible)")
    print(f"Loss        : {compute_loss(y, forward(X, np.zeros(2), 0)):.4f}  (~log(2) = 0.693)")
