import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# I.1 - Je crée un vecteur x avec 600 valeurs entre -3 et 3
# ============================================================
x = np.linspace(-3, 3, 600)

# ============================================================
# I.2 - Je définis les fonctions d'activation dans un dictionnaire
# ============================================================
activations = {
    "Relu":           lambda x: np.maximum(0, x),
    "Sigmoid":        lambda x: 1 / (1 + np.exp(-x)),
    "Sigmoid_stable": lambda x: np.where(x > 0,
                                          1 / (1 + np.exp(-x)),
                                          np.exp(x) / (1 + np.exp(x))),
    "Tanh":           lambda x: np.tanh(x),
    "LeakyRelu":      lambda x: np.where(x > 0, x, 0.1 * x)
}

# Dérivées de chaque fonction
d_activations = {
    "Relu":           ("z",   lambda z:   np.where(z > 0, 1, 0)),
    "Sigmoid":        ("out", lambda out: out * (1 - out)),
    "Sigmoid_stable": ("out", lambda out: out * (1 - out)),
    "Tanh":           ("out", lambda out: 1 - out**2),
    "LeakyRelu":      ("z",   lambda z:   np.where(z > 0, 1, 0.1))
}

# ============================================================
# I.4 - Je définis les couleurs et marqueurs pour chaque courbe
# ============================================================
couleurs = {
    "Relu":           "tab:blue",
    "Sigmoid":        "tab:green",
    "Sigmoid_stable": "tab:purple",
    "Tanh":           "tab:red",
    "LeakyRelu":      "tab:orange"
}
markers = {
    "Relu":           "o",
    "Sigmoid":        "s",
    "Sigmoid_stable": "D",
    "Tanh":           "^",
    "LeakyRelu":      "*"
}

# ============================================================
# II - Je trace les 4 activations sur le même graphique
# ============================================================
plt.figure(figsize=(8, 6))
for nom in activations:
    y = activations[nom](x)
    plt.plot(x, y, label=nom, color=couleurs[nom],
             marker=markers[nom], markersize=5, markevery=50)
plt.title("Comparaison des fonctions d'activation")
plt.xlabel("X")
plt.ylabel("Y=f(x)")
plt.grid(True)
plt.legend()
plt.show()

# ============================================================
# III - Je crée une grille 2x2 pour tracer chaque fonction séparément
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
axes_flat = axes.ravel()
noms_4 = ["Relu", "Sigmoid", "Sigmoid_stable", "Tanh"]
for nom, ax in zip(noms_4, axes_flat):
    y = activations[nom](x)
    ax.plot(x, y, label=nom, color=couleurs[nom],
            marker=markers[nom], markersize=5, markevery=50)
    ax.set_title(nom)
    ax.set_xlabel("X")
    ax.set_ylabel(f"Y={nom}(x)")
    ax.grid(True)
    ax.legend()
plt.tight_layout()
plt.show()

# ============================================================
# IV - J'ajoute Softplus et ELU au dictionnaire
# ============================================================
activations["Softplus"] = lambda x: np.log(1 + np.exp(x))
activations["ELU"]      = lambda x: np.where(x > 0, x, np.exp(x) - 1)
couleurs["Softplus"] = "tab:brown"
couleurs["ELU"]      = "tab:pink"
markers["Softplus"]  = "x"
markers["ELU"]       = "+"

# IV.2 - Tracé comparatif des 6 courbes
plt.figure(figsize=(8, 6))
for nom in activations:
    y = activations[nom](x)
    plt.plot(x, y, label=nom, color=couleurs[nom],
             marker=markers[nom], markersize=5, markevery=50)
plt.title("Comparaison des fonctions d'activation")
plt.xlabel("X")
plt.ylabel("Y=f(x)")
plt.grid(True)
plt.legend()
plt.show()

# IV.3 - Je trace chaque courbe dans sa propre sous-figure
def sub_tracer(rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(10, 12),
                             sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for nom, ax in zip(activations, axes_flat):
        y = activations[nom](x)
        ax.plot(x, y, label=nom, color=couleurs[nom],
                marker=markers[nom], markersize=5, markevery=50)
        ax.set_title(nom)
        ax.set_xlabel("X")
        ax.set_ylabel(f"Y={nom}(x)")
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    plt.show()

sub_tracer(3, 2)

# ============================================================
# V.2 - Je prépare le dataset XOR
# ============================================================
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)
print("X.shape:", X.shape)  # (4, 2)
print("y.shape:", y.shape)  # (4, 1)

# V.3 - Je visualise les points XOR
plt.figure(figsize=(5, 5))
sc = plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="viridis",
                 s=200, edgecolor='k')
plt.colorbar(sc)
plt.title("Points de Xor")
plt.xlabel("Attribut x1")
plt.ylabel("Attribut x2")
plt.grid(True)
plt.show()

# V.4 - J'initialise les paramètres W1, b1, W2, b2
def init_params(input_dim, hidden_dim, output_dim, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.5, size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0, 0.5, size=(hidden_dim, output_dim))
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2

W1, b1, W2, b2 = init_params(2, 3, 1, seed=0)
print("W1.shape:", W1.shape, " b1.shape:", b1.shape)
print("W2.shape:", W2.shape, " b2.shape:", b2.shape)

# V.5 - Je définis les fonctions d'activation pour le réseau
def tanh_act(z):
    return np.tanh(z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def d_tanh_from_out(out):
    return 1 - out**2

def d_sigmoid_from_out(out):
    return out * (1 - out)

# Couche cachée : tanh / Couche de sortie : sigmoid
act_hid   = tanh_act
act_out   = sigmoid
d_act_hid = d_tanh_from_out
d_act_out = d_sigmoid_from_out

# V.6 - Je code la propagation avant (forward pass)
def forward(X, W1, b1, W2, b2, act_hid, act_out):
    Z1    = X @ W1 + b1       # produit matriciel + biais
    A1    = act_hid(Z1)       # activation couche cachée
    Z2    = A1 @ W2 + b2      # produit matriciel + biais
    y_hat = act_out(Z2)       # activation couche de sortie
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache

y_hat, cache = forward(X, W1, b1, W2, b2, act_hid, act_out)
print("y_hat:\n", y_hat)
print("y_hat shape:", y_hat.shape)  # (4,1)

# V.7 - Je calcule l'erreur moyenne entre les prédictions et les vraies valeurs
def mse(y_hat, y):
    N = y.shape[0]
    return (1 / N) * np.sum((y_hat - y)**2)

print("Loss:", mse(y_hat, y))

# V.8 + V.9 - Boucle d'entraînement avec forward, loss, backprop et mise à jour
def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=2000,
          f_act_hid=tanh_act, f_act_out=sigmoid):
    losses = []

    for epoch in range(epochs):
        # --- Forward ---
        y_hat, (Xc, Z1, A1, Z2, yhc) = forward(
            X, W1, b1, W2, b2, f_act_hid, f_act_out)

        # --- Loss ---
        L = mse(y_hat, y)
        losses.append(L)

        # --- Backprop ---
        N = y.shape[0]

        # Etape 1 : gradient de la loss
        dY  = 2 * (y_hat - y) / N

        # Etape 2 : dérivée de sigmoid pour remonter vers Z2
        dZ2 = dY * d_sigmoid_from_out(yhc)

        # Etape 3 : gradients de W2 et b2
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        # Etape 4 : propager l'erreur vers la couche cachée
        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * d_tanh_from_out(A1)

        # Etape 5 : gradients de W1 et b1
        dW1 = Xc.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        # --- Mise à jour des paramètres ---
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if epoch % 400 == 0:
            print(f"epoch={epoch:4d}  loss={L:.6f}")

    return W1, b1, W2, b2, losses

W1t, b1t, W2t, b2t, losses = train(X, y, W1, b1, W2, b2,
                                    lr=0.8, epochs=4000)

y_pred, _ = forward(X, W1t, b1t, W2t, b2t, act_hid, act_out)
print("Probas:\n", y_pred)
print("Classes:\n", (y_pred >= 0.5).astype(int))

# V.10 - Je trace la courbe pour voir si la loss diminue bien
plt.figure(figsize=(8, 4))
plt.plot(losses, color="tab:blue")
plt.title("Convergence de la loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()


# ============================================================
# PARTIE B — Dataset bruité + Evaluation du modèle
# ============================================================
 
# I.2 - Je génère un dataset XOR bruité
def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=0):
    rng = np.random.default_rng(seed)
 
    # les 4 coins du XOR avec leurs labels
    coins  = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
    labels = np.array([[0],[1],[1],[0]], dtype=float)
 
    # je duplique chaque coin n fois
    x = np.repeat(coins, n, axis=0)
    y = np.repeat(labels, n, axis=0)
 
    # j'ajoute un bruit gaussien sur les coordonnées
    x += rng.normal(0, noise, x.shape)
 
    # j'inverse aléatoirement certains labels
    mask    = rng.random(len(y)) < flip
    y[mask] = 1 - y[mask]
 
    return x, y
 
# I.3 - Je génère le dataset
X, y = make_noisy_xor(n=100, noise=0.05, flip=0.04)
print("Taille du dataset:", X.shape)  # (400, 2)
 
# ============================================================
# II - Je sépare les données en train et test
# ============================================================
def split_dataset(X, y, test_ratio=0.2, seed=0):
    rng     = np.random.default_rng(seed)
    N       = len(X)
    indices = np.arange(N)
    rng.shuffle(indices)
 
    cut       = int((1 - test_ratio) * N)
    train_idx = indices[:cut]
    test_idx  = indices[cut:]
 
    # je sépare X et y en train et test
    X_train = X[train_idx]
    X_test  = X[test_idx]
    y_train = y[train_idx]
    y_test  = y[test_idx]
 
    return X_train, X_test, y_train, y_test
 
X_train, X_test, y_train, y_test = split_dataset(X, y)
print("Train size:", X_train.shape)  # (320, 2)
print("Test  size:", X_test.shape)   # (80, 2)
 
# ============================================================
# III - J'entraîne le modèle sur les données d'entraînement
# ============================================================
W1, b1, W2, b2 = init_params(2, 3, 1, seed=0)
 
W1, b1, W2, b2, losses = train(X_train, y_train, W1, b1, W2, b2,
                                lr=0.5, epochs=10000)
 
# ============================================================
# IV - Je fais les prédictions sur les données de test
# ============================================================
y_score, _ = forward(X_test, W1, b1, W2, b2, act_hid, act_out)
 
# je convertis les probabilités en classes 0 ou 1
threshold   = 0.5
y_pred_test = (y_score >= threshold).astype(int)
print("Classes prédites (5 premiers):\n", y_pred_test[:5])
 
# ============================================================
# V - Matrice de confusion : TP, TN, FP, FN
# ============================================================
def confusion_matrix(y_true, y_pred):
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
 
    # TP : vrai 1 prédit 1
    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    # TN : vrai 0 prédit 0
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    # FP : vrai 0 prédit 1
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    # FN : vrai 1 prédit 0
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
 
    return TP, TN, FP, FN
 
TP, TN, FP, FN = confusion_matrix(y_test, y_pred_test)
print("TP :", TP)
print("TN :", TN)
print("FP :", FP)
print("FN :", FN)
 
# j'affiche la matrice de confusion en image
cm     = np.array([[TP, FN], [FP, TN]])
cm_txt = np.array([["TP\n"+str(TP), "FN\n"+str(FN)],
                   ["FP\n"+str(FP), "TN\n"+str(TN)]])
 
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues", alpha=0.5)
plt.title("Matrice de confusion")
plt.colorbar()
plt.xticks([0, 1], ["Prédit 1", "Prédit 0"])
plt.yticks([0, 1], ["Réel 1",  "Réel 0"])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm_txt[i, j], ha="center", va="center", fontsize=12)
plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.show()
 
# ============================================================
# VI - Je calcule les métriques de classification
# ============================================================
def classification_metrics(TP, TN, FP, FN):
    accuracy  = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return accuracy, precision, recall, f1
 
accuracy, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
print("Accuracy  :", accuracy)
print("Precision :", precision)
print("Recall    :", recall)
print("F1        :", f1)
 
# ============================================================
# VII - Courbe ROC et AUC
# ============================================================
def roc_curve(y_true, y_score):
    thresholds = np.linspace(1, 0, 200)
    TPR = []
    FPR = []
 
    for t in thresholds:
        y_pred          = (y_score >= t).astype(int)
        TP, TN, FP, FN  = confusion_matrix(y_true, y_pred)
 
        # TPR = taux de vrais positifs
        tpr = TP / (TP + FN) if (TP + FN) > 0 else 0
        # FPR = taux de faux positifs
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0
 
        TPR.append(tpr)
        FPR.append(fpr)
 
    return np.array(FPR), np.array(TPR)
 
FPR, TPR = roc_curve(y_test, y_score)
 
# je calcule l'AUC (aire sous la courbe ROC)
import scipy.integrate as integr
auc = integr.trapezoid(TPR, FPR)
print("AUC =", auc)
 
# je trace la courbe ROC
plt.figure(figsize=(6, 5))
plt.plot(FPR, TPR, color="tab:blue", label=f"ROC (AUC = {auc:.2f})")
plt.plot([0, 1], [0, 1], color="orange", linestyle="--", label="Random")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()