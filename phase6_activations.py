"""
Phase 6 : Impact de la fonction d'activation sur la convergence

Meme architecture, meme learning rate, meme dataset (MNIST).
Seule l'activation des couches cachees change : sigmoid / tanh / relu.

Resultat attendu : ReLU converge nettement plus vite que sigmoid
(pas de vanishing gradient sur les positifs).
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time


(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test = X_test.reshape(-1, 784).astype("float32") / 255.0

activations = ["sigmoid", "tanh", "relu"]
results = []
histories = {}

for activation in activations:
    print(f"\n--- Entrainement avec activation = {activation} ---")
    tf.random.set_seed(42)

    model = keras.Sequential([
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense(128, activation=activation),
        keras.layers.Dense(64, activation=activation),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    start = time.time()
    hist = model.fit(
        X_train, y_train,
        epochs=10, batch_size=64, validation_split=0.1, verbose=0,
    )
    elapsed = time.time() - start

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    val_losses = hist.history["val_loss"]

    # Premiere epoch ou val_loss < 0.1
    conv = next((i + 1 for i, v in enumerate(val_losses) if v < 0.1), "N/A")

    results.append({
        "activation": activation,
        "val_loss_final": val_losses[-1],
        "test_accuracy": test_acc,
        "convergence_epoch_sub01": conv,
        "train_time_s": elapsed,
    })
    histories[activation] = val_losses

# ------------------------------------------------------------
# Tableau comparatif
# ------------------------------------------------------------
print("\n=== TABLEAU COMPARATIF ===")
print(f"{'Activation':10s} | {'Val loss final':14s} | {'Test acc':9s} | {'Epoch <0.1':11s} | {'Temps (s)':10s}")
print("-" * 70)
for r in results:
    print(f"{r['activation']:10s} | {r['val_loss_final']:14.4f} | {r['test_accuracy']:9.4f} | "
          f"{str(r['convergence_epoch_sub01']):11s} | {r['train_time_s']:10.0f}")

# ------------------------------------------------------------
# Courbe superposee
# ------------------------------------------------------------
plt.figure(figsize=(10, 5))
for activation, val_losses in histories.items():
    plt.plot(range(1, len(val_losses) + 1), val_losses, label=activation, linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Val Loss")
plt.title("Convergence selon la fonction d'activation (MNIST)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig("phase6_activations_curve.png", dpi=100, bbox_inches="tight")
print("\nCourbe sauvegardee : phase6_activations_curve.png")
