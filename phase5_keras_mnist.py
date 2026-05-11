"""
Phase 5 : Passage a Keras sur MNIST flatten

On compare le code NumPy from scratch (phases 1-4) avec l'API Keras :
  - architecture : 784 -> 128 -> 64 -> 10 (softmax)
  - optimiseur : Adam
  - loss : sparse_categorical_crossentropy
  - objectif : val_accuracy > 97% en 5 epochs

Pre-requis : pip install tensorflow
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time


# ------------------------------------------------------------
# 1. Chargement et preprocessing
# ------------------------------------------------------------
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test = X_test.reshape(-1, 784).astype("float32") / 255.0

print(f"Train : {X_train.shape} | Test : {X_test.shape}")
print(f"Classes : {np.unique(y_train)}")

# ------------------------------------------------------------
# 2. Modele Sequential
# ------------------------------------------------------------
tf.random.set_seed(42)
model = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ------------------------------------------------------------
# 3. Entrainement
# ------------------------------------------------------------
start = time.time()
history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1,
)
elapsed = time.time() - start

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTemps d'entrainement : {elapsed:.1f}s")
print(f"Test accuracy        : {test_acc:.4f}")
print(f"Test loss            : {test_loss:.4f}")

# ------------------------------------------------------------
# 4. Courbes
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"], label="train")
axes[0].plot(history.history["val_loss"], label="val")
axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["accuracy"], label="train")
axes[1].plot(history.history["val_accuracy"], label="val")
axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("phase5_mnist_curves.png", dpi=100, bbox_inches="tight")
print("Courbes sauvegardees : phase5_mnist_curves.png")

# ------------------------------------------------------------
# 5. Comparaison NumPy vs Keras
# ------------------------------------------------------------
print("\n=== COMPARAISON NUMPY FROM-SCRATCH vs KERAS ===")
print(f"{'Aspect':22s} | {'NumPy':35s} | {'Keras':30s}")
print("-" * 95)
print(f"{'Lignes de code':22s} | {'~80 lignes pour 2 couches':35s} | {'~15 lignes':30s}")
print(f"{'Forward pass':22s} | {'A la main':35s} | {'Automatique':30s}")
print(f"{'Backprop':22s} | {'A la main':35s} | {'model.fit (autograd)':30s}")
print(f"{'MNIST 97% accuracy':22s} | {'Demanderait des heures':35s} | {'5 epochs, ' + str(round(elapsed)) + 's':30s}")
print(f"{'Debogage':22s} | {'Erreur de shape mysterieuse':35s} | {'Erreur claire avec shapes':30s}")
