# TP Deep Learning - Jour 1 : PMC from scratch

> Auteur : **Mouad AOUGHANE**
> Objectif : construire un Perceptron Multi-Couches **à la main** avec NumPy,
> puis comparer avec l'API Keras sur des datasets réels.

---

## Sommaire

- [Principe général](#principe-général)
- [Les 8 phases](#les-8-phases)
- [Installation](#installation)
- [Exécution](#exécution)
- [Détails par phase](#détails-par-phase)

---

## Principe général

Un neurone artificiel est une mini-fonction mathématique :

```
        x1 ──┐
              \\   w1
               \\
        x2 ────●─── z = w1·x1 + w2·x2 + b ──► activation(z) ──► y_hat
               /   w2
              /
              b (biais)
```

L'entraînement repose sur 4 étapes répétées à chaque epoch :

1. **Forward pass** : `z = X @ W + b`, puis `y_hat = activation(z)`
2. **Loss** : on mesure l'écart entre `y_hat` et `y` (BCE en classification binaire)
3. **Backpropagation** : on remonte le gradient `∂L/∂W` via la chain rule
4. **Update** : `W ← W - lr · dW`

Pour sigmoid + BCE, les calculs se simplifient :
```
error = y_hat - y
dW    = (1/n) · Xᵀ @ error
db    = mean(error)
```

---

## Les 8 phases

| Phase | Fichier | Sujet | Outils |
|-------|---------|-------|--------|
| 1 | [phase1_neurone.py](phase1_neurone.py) | Neurone unique, forward + BCE (poids fixes) | NumPy |
| 2 | [phase2_gradient.py](phase2_gradient.py) | Descente de gradient, courbe de loss | NumPy |
| 3 | [phase3_xor.py](phase3_xor.py) | XOR avec réseau 2-2-1 (non-linéaire) | NumPy |
| 4 | [phase4_spirale.py](phase4_spirale.py) | Spirale 2D, 2-64-64-1, ReLU + He init | NumPy |
| 5 | [phase5_keras_mnist.py](phase5_keras_mnist.py) | MNIST avec Keras (>97% accuracy) | Keras |
| 6 | [phase6_activations.py](phase6_activations.py) | Comparaison sigmoid / tanh / relu | Keras |
| 7 | [phase7_learning_rate.py](phase7_learning_rate.py) | Variation du learning rate (1e-7, 1e-3, 1.0) | Keras |
| 8 | [phase8_pipeline_personnel.py](phase8_pipeline_personnel.py) | NumPy vs Keras sur Breast Cancer | NumPy + Keras |

---

## Installation

```powershell
pip install numpy matplotlib tensorflow scikit-learn
```

Les phases 1 à 4 ne nécessitent **que** NumPy + matplotlib.
Les phases 5 à 8 nécessitent en plus tensorflow (et scikit-learn pour la phase 8).

---

## Exécution

Chaque phase est un script autonome :

```powershell
python phase1_neurone.py
python phase2_gradient.py
python phase3_xor.py
python phase4_spirale.py
python phase5_keras_mnist.py
python phase6_activations.py
python phase7_learning_rate.py
python phase8_pipeline_personnel.py
```

Chacun produit son image PNG correspondante.

---

## Détails par phase

### Phase 1 — Neurone unique (forward only)

On code `sigmoid`, `forward`, `compute_loss` (BCE) et on observe les prédictions
avec des poids **fixés à la main** (`w = [0.5, -0.3], b = 0.1`). Trois scénarios sont testés :
normal, entrées nulles, poids nuls (loss = log(2) ≈ 0.693).

### Phase 2 — Descente de gradient

On ajoute la boucle d'entraînement (50 epochs, `lr=0.1`). Le gradient utilise la forme
simplifiée sigmoid + BCE. La courbe `phase2_loss_curve.png` montre la décroissance.

### Phase 3 — XOR (architecture 2-2-1)

XOR n'est **pas linéairement séparable** : aucune droite ne peut séparer
`(0,0), (1,1)` de `(0,1), (1,0)`. On ajoute une **couche cachée** de 2 neurones
sigmoid et on implémente la backpropagation à 2 couches via la chain rule :

```
dérivée de sigmoid : σ'(x) = σ(x) · (1 - σ(x)) = a1 · (1 - a1)
error1 = (error2 @ W2.T) * a1 * (1 - a1)
```

> **Note** : la seed est fixée à 3 car certaines initialisations (seed 0, 1, 2 avec ce setup)
> conduisent à un minimum local où l'accuracy reste à 50%. C'est un piège classique
> du réseau 2-2-1 avec sigmoid.

Résultat : 100% d'accuracy en ~3000 epochs, frontière de décision non-linéaire visible.

### Phase 4 — Spirale 2D (architecture 2-64-64-1, ReLU)

Deux spirales entrelacées, fortement non-linéaires. On utilise :
- **ReLU** dans les couches cachées (pas de saturation comme sigmoid)
- **He initialization** : `std = sqrt(2 / n_entrées)`, adaptée à ReLU
- 3 couches : `2 → 64 → 64 → 1`
- Dérivée de ReLU : 1 si `x > 0`, sinon 0

Résultat : 100% d'accuracy en 8000 epochs, frontière qui suit les spirales.

### Phase 5 — Keras sur MNIST

Passage à l'API Keras Sequential :
```python
keras.Sequential([
    Dense(128, activation="relu"),
    Dense(64,  activation="relu"),
    Dense(10,  activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1)
```

Résultat : **97%+ de test accuracy** en 5 epochs (~12s). Le tableau final
compare NumPy vs Keras en lignes de code, gestion des shapes, débogage.

### Phase 6 — Impact de l'activation

Même architecture (`128-64`), seule l'activation change. Tableau et courbe superposée
montrent que **ReLU converge plus vite que sigmoid** sur MNIST, à cause du vanishing
gradient de sigmoid.

### Phase 7 — Impact du learning rate

Trois valeurs testées :
- `1e-7` : trop petit, la loss bouge à peine → le réseau n'apprend pas
- `1e-3` : sweet spot, convergence lisse
- `1.0`  : trop grand, la loss oscille ou explose

Courbe en échelle log (`phase7_lr_curve.png`) rend les extrêmes lisibles.

### Phase 8 — Pipeline complet : Breast Cancer

Dataset réel `sklearn.datasets.load_breast_cancer` (569 exemples, 30 features) :
1. Split train/test 80/20 (stratifié)
2. Normalisation `StandardScaler` (fit sur train uniquement, pas de data leakage)
3. Pipeline NumPy from-scratch : `30 → 16 → 8 → 1`, ReLU + sigmoid, He init
4. Pipeline Keras : même architecture
5. Comparaison des accuracies finales

Résultat typique : NumPy ≈ 96.5%, Keras ≈ 97.4%. Gain Keras modeste sur un petit
dataset, mais avec **10× moins de code** et une boucle d'entraînement gratuite.

---

## Concepts clés acquis

| Concept | Rôle |
|---------|------|
| **Poids `W`** | Ce que le réseau apprend |
| **Biais `b`** | Translation de la frontière |
| **Activation** | Non-linéarité (sigmoid, ReLU, tanh, softmax) |
| **Loss** | Mesure de l'erreur (BCE, CCE, RMSE) |
| **Gradient** | Direction de descente |
| **Chain rule** | Multiplication des dérivées locales couche par couche |
| **Learning rate** | Taille du pas de mise à jour |
| **He init** | `std = sqrt(2/n_in)`, adaptée à ReLU |
| **Vanishing gradient** | Problème de sigmoid en profondeur |
| **Forward / Backward pass** | Calcul des prédictions / des gradients |

---

## Pour aller plus loin

- Comparer SGD vs Adam sur la phase 7
- Tester d'autres datasets sklearn en phase 8 (`load_wine`, `load_digits`, `fetch_california_housing`)
- Ajouter de la régularisation (Dropout, L2) sur la phase 5
- Implémenter softmax + categorical cross-entropy en NumPy pour MNIST
