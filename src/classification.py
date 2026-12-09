"""Step 5 - Classification: predict Home win / Draw / Away win.

7 classifiers from the IML syllabus, light hyper-parameter tuning with time-series
cross-validation on the training seasons, then evaluation on the unseen 2025/26 season.
Benchmarks: always predict "Home win", and class frequencies (the "know nothing" model).
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix, ConfusionMatrixDisplay
from config import RES, FIG, RANDOM_STATE, season_label, TEST_SEASON
from data_utils import split, CLASSES, CLASS_NAMES

R = RANDOM_STATE
MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=5000), {"clf__C": [0.003, 0.01, 0.03, 0.1, 1]}),
    "Naive Bayes": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-3, 1e-1]}),
    "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [25, 50, 100, 150], "clf__weights": ["uniform"]}),
    # Platt scaling turns SVM scores into probabilities (same as the old SVC(probability=True))
    "SVM (RBF)": (CalibratedClassifierCV(SVC(kernel="rbf", random_state=R), method="sigmoid", ensemble=False),
                  {"clf__estimator__C": [0.1, 1], "clf__estimator__gamma": ["scale", 0.01]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=R),
                      {"clf__max_depth": [2, 3, 4, 6], "clf__min_samples_leaf": [50]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=R, n_jobs=-1),
                      {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [30]}),
    "Neural Network (MLP)": (MLPClassifier(hidden_layer_sizes=(16,), max_iter=3000, early_stopping=True,
                                           random_state=R),
                             {"clf__alpha": [1, 10, 30]}),
}


def scores(y, proba, name):
    pred = np.array(CLASSES)[proba.argmax(1)]
    return {"model": name, "accuracy": accuracy_score(y, pred),
            "macro_F1": f1_score(y, pred, average="macro"),
            "log_loss": log_loss(y, proba, labels=CLASSES),
            "draws_predicted": int((pred == "D").sum())}


def main():
    train, test, feats = split()
    Xtr, ytr = train[feats], train.FTR
    Xte, yte = test[feats], test.FTR
    cv = TimeSeriesSplit(n_splits=5)

    rows, probas, fitted, best_params = [], {}, {}, {}
    for name, (clf, grid) in MODELS.items():
        pipe = Pipeline([("scale", StandardScaler()), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_log_loss", n_jobs=-1).fit(Xtr, ytr)
        p = gs.best_estimator_.predict_proba(Xte)
        rows.append(scores(yte, p, name) | {"cv_log_loss": -gs.best_score_})
        probas[name], fitted[name] = p, gs.best_estimator_
        best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        print(f"  {name:<22} acc {rows[-1]['accuracy']:.3f}  logloss {rows[-1]['log_loss']:.4f}  {best_params[name]}")

    # benchmarks
    n = len(yte)
    home = np.tile([0.0, 0.0, 1.0], (n, 1)); home = np.clip(home, 1e-3, 1); home /= home.sum(1, keepdims=True)
    prior = ytr.value_counts(normalize=True)[CLASSES].to_numpy()
    bench = [scores(yte, home, "Always 'Home win'"),
             scores(yte, np.tile(prior, (n, 1)), "Class frequencies (prior)")]

    res = pd.DataFrame(rows + bench).round(4)
    res["type"] = ["model"] * len(rows) + ["benchmark"] * len(bench)
    res = res.sort_values(["type", "log_loss"], ascending=[False, True])
    res.to_csv(RES / "classification_results.csv", index=False)
    json.dump(best_params, open(RES / "best_params.json", "w"), indent=2)
    print("\n" + res.to_string(index=False))

    best = res[res.type == "model"].iloc[0].model
    (RES / "best_classifier.txt").write_text(best)
    print(f"\nBest model by test log loss: {best}")

    # chart: log loss comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    r = res[res.model != "Always 'Home win'"].sort_values("log_loss", ascending=False)
    colors = ["#c05621" if t == "benchmark" else "#2b6cb0" for t in r.type]
    ax.barh(r.model, r.log_loss, color=colors)
    for i, v in enumerate(r.log_loss):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(r.log_loss.min() - 0.05, r.log_loss.max() + 0.03)
    ax.set_xlabel(f"Test log loss, {season_label(TEST_SEASON)} (lower is better)")
    ax.set_title("Classifiers (blue) vs benchmarks (orange)")
    plt.tight_layout(); plt.savefig(FIG / "10_classifier_logloss.png"); plt.close()

    # confusion matrices: best model vs Naive Bayes (the only model that tries to predict draws)
    other = "Naive Bayes" if best != "Naive Bayes" else res[res.type == "model"].iloc[1].model
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (title, p) in zip(axes, [(best, probas[best]), (other, probas[other])]):
        pred = np.array(CLASSES)[p.argmax(1)]
        cm = confusion_matrix(yte, pred, labels=CLASSES)
        ConfusionMatrixDisplay(cm, display_labels=[CLASS_NAMES[c] for c in CLASSES]).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{title} (acc {accuracy_score(yte, pred):.1%})"); ax.grid(False)
    plt.tight_layout(); plt.savefig(FIG / "11_confusion_matrices.png"); plt.close()

    # calibration: when the model says 60%, does it happen 60% of the time?
    fig, ax = plt.subplots(figsize=(6, 5))
    for title, p, c in [(best, probas[best], "#2b6cb0"), (other, probas[other], "#c05621")]:
        y1 = np.concatenate([(yte.to_numpy() == k).astype(float) for k in CLASSES])
        p1 = np.concatenate([p[:, i] for i in range(3)])
        bins = np.linspace(0, 1, 11); idx = np.digitize(p1, bins) - 1
        xs = [p1[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
        ys = [y1[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
        ax.plot(xs, ys, "o-", color=c, label=title)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration on test season"); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "12_calibration.png"); plt.close()


if __name__ == "__main__":
    main()
