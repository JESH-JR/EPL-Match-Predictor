"""Step 6 - Softmax (multinomial logistic) regression from scratch with gradient descent.

Model      : P(y = k | x) = softmax(W x + b)_k
Loss       : J(W) = -(1/m) sum_i log P(y_i | x_i)  +  (lambda/2) ||W||^2
Gradient   : dJ/dW = (1/m) X^T (P - Y)  +  lambda W        (Y = one-hot targets)
Update     : W <- W - eta * dJ/dW

Compares batch gradient descent (several learning rates) and mini-batch SGD,
then checks the result against sklearn's LogisticRegression.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from config import RES, FIG, RANDOM_STATE
from data_utils import split, CLASSES


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)          # numerical stability
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class SoftmaxRegressionGD:
    def __init__(self, lr=0.1, epochs=1000, l2=0.0, batch_size=None, seed=RANDOM_STATE):
        self.lr, self.epochs, self.l2, self.batch_size = lr, epochs, l2, batch_size
        self.rng = np.random.default_rng(seed)

    def _loss(self, X, Y):
        P = softmax(X @ self.W + self.b)
        return -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)) + 0.5 * self.l2 * np.sum(self.W ** 2)

    def fit(self, X, y):
        Y = (y[:, None] == np.array(CLASSES)[None, :]).astype(float)     # one-hot
        m, d = X.shape
        self.W, self.b = np.zeros((d, len(CLASSES))), np.zeros(len(CLASSES))
        self.history = []
        bs = self.batch_size or m
        for _ in range(self.epochs):
            idx = self.rng.permutation(m) if bs < m else np.arange(m)
            for s in range(0, m, bs):
                j = idx[s:s + bs]
                P = softmax(X[j] @ self.W + self.b)
                G = P - Y[j]
                self.W -= self.lr * (X[j].T @ G / len(j) + self.l2 * self.W)
                self.b -= self.lr * G.mean(axis=0)
            self.history.append(self._loss(X, Y))
        return self

    def predict_proba(self, X):
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        return np.array(CLASSES)[self.predict_proba(X).argmax(1)]


def main():
    train, test, feats = split()
    sc = StandardScaler().fit(train[feats])
    Xtr, Xte = sc.transform(train[feats]), sc.transform(test[feats])
    ytr, yte = train.FTR.to_numpy(), test.FTR.to_numpy()
    l2 = 0.01

    runs = {
        "Batch GD, eta=0.01": SoftmaxRegressionGD(lr=0.01, epochs=1500, l2=l2),
        "Batch GD, eta=0.1": SoftmaxRegressionGD(lr=0.1, epochs=1500, l2=l2),
        "Batch GD, eta=1.0": SoftmaxRegressionGD(lr=1.0, epochs=1500, l2=l2),
        "Mini-batch SGD (64), eta=0.01": SoftmaxRegressionGD(lr=0.01, epochs=150, l2=l2, batch_size=64),
    }
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, m in runs.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)
        rows.append({"model": name, "final_train_loss": m.history[-1],
                     "test_accuracy": accuracy_score(yte, m.predict(Xte)),
                     "test_log_loss": log_loss(yte, p, labels=CLASSES)})
        ax.plot(range(1, len(m.history) + 1), m.history, label=name)
    ax.set_xscale("log"); ax.set_xlabel("Epoch (log scale)"); ax.set_ylabel("Training loss J(W)")
    ax.set_title("Softmax regression from scratch: effect of learning rate")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "13_gradient_descent_loss.png"); plt.close()

    # sklearn equivalent: its objective  C*sum(CE) + 0.5||W||^2  ==  mean(CE) + (1/(2Cm))||W||^2
    C = 1 / (l2 * len(ytr))
    sk = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
    p = sk.predict_proba(Xte)
    rows.append({"model": "sklearn LogisticRegression (same lambda)",
                 "final_train_loss": np.nan,
                 "test_accuracy": accuracy_score(yte, sk.predict(Xte)),
                 "test_log_loss": log_loss(yte, p, labels=CLASSES)})
    ours = min(runs.values(), key=lambda m: m.history[-1])   # best-converged run
    # softmax weights are defined up to a constant shift per feature, so compare centred weights
    w1 = ours.W - ours.W.mean(1, keepdims=True)
    w2 = sk.coef_.T - sk.coef_.T.mean(1, keepdims=True)
    max_diff = float(np.abs(w1 - w2).max())

    res = pd.DataFrame(rows).round(4)
    res.to_csv(RES / "softmax_gd_results.csv", index=False)
    print(res.to_string(index=False))
    print(f"\nMax |weight difference| vs sklearn: {max_diff:.4f}  (close to 0 => same solution)")
    (RES / "softmax_gd_weight_check.txt").write_text(f"max_abs_weight_diff_vs_sklearn={max_diff:.6f}\n")


if __name__ == "__main__":
    main()
