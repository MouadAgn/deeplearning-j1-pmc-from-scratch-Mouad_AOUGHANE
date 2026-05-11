"""
Phase 7 : Impact du learning rate sur la convergence

Meme reseau, meme activation (ReLU), seul le learning rate change :
  - 1e-7 : trop petit, le reseau n'apprend quasiment rien
  - 1e-3 : sweet spot, convergence rapide et stable
  - 1.0  : trop grand, la loss explose ou oscille

Resultat attendu : la courbe superposee montre clairement le sweet spot.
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

learning_rates = [1e-7, 1e-3, 1.0]
lr_labels = ["trop petit (1e-7)", "sweet spot (1e-3)", "trop grand (1.0)"]

results = []
histories = {}

for lr, label in zip(learning_rates, lr_labels):
    print(f"\n--- learning_rate = {lr:.0e} ({label}) ---")
    tf.random.set_seed(42)

    model = keras.Sequential([
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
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

    results.append({
        "lr": lr,
        "label": label,
        "val_loss_final": hist.history["val_loss"][-1],
        "test_accuracy": test_acc,
        "train_time_s": elapsed,
    })
    histories[label] = hist.history["val_loss"]

# ------------------------------------------------------------
# Tableau
# ------------------------------------------------------------
print("\n=== TABLEAU COMPARATIF LEARNING RATE ===")
print(f"{'LR':>8s} | {'Label':22s} | {'Val loss':10s} | {'Test acc':9s} | {'Temps (s)':10s}")
print("-" * 75)
for r in results:
    print(f"{r['lr']:8.0e} | {r['label']:22s} | {r['val_loss_final']:10.4f} | "
          f"{r['test_accuracy']:9.4f} | {r['train_time_s']:10.0f}")

# ------------------------------------------------------------
# Courbe superposee (echelle log pour rendre les extremes lisibles)
# ------------------------------------------------------------
plt.figure(figsize=(10, 5))
for label, val_losses in histories.items():
    plt.plot(range(1, len(val_losses) + 1), val_losses, label=label, linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Val Loss (echelle log)")
plt.title("Impact du learning rate sur la convergence (MNIST)")
plt.legend(); plt.yscale("log")
plt.grid(True, alpha=0.3, which="both")
plt.savefig("phase7_lr_curve.png", dpi=100, bbox_inches="tight")
print("\nCourbe sauvegardee : phase7_lr_curve.png")
