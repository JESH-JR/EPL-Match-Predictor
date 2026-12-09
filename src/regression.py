"""Step 3 - Regression: predict home goals and away goals.

Models (from the IML syllabus): Linear, Polynomial (+ Ridge regularisation), SVR, Random Forest.
Metrics: MSE, MAE, R^2. Also an overfitting demo: polynomial degree vs train/test error.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import RES, FIG, RANDOM_STATE
from data_utils import split


def make_models():
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Polynomial (deg 2) + Ridge": make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=300)),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=0.3, epsilon=0.5)),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                                         random_state=RANDOM_STATE, n_jobs=-1),
    }


def overfitting_demo(Xtr, ytr, Xte, yte):
    """Plain polynomial regression overfits as degree grows; Ridge keeps test error down."""
    rows = []
    for deg in (1, 2, 3):
        for name, reg in [("No regularisation", LinearRegression()), ("Ridge", Ridge(alpha=300 * deg))]:
            m = make_pipeline(StandardScaler(), PolynomialFeatures(deg), reg).fit(Xtr, ytr)
            rows.append({"degree": deg, "model": name,
                         "train_MSE": mean_squared_error(ytr, m.predict(Xtr)),
                         "test_MSE": mean_squared_error(yte, m.predict(Xte))})
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, ls in [("No regularisation", "-"), ("Ridge", "--")]:
        s = r[r.model == name]
        ax.plot(s.degree, s.train_MSE, ls, marker="o", color="#2b6cb0", label=f"Train - {name}")
        ax.plot(s.degree, s.test_MSE, ls, marker="s", color="#c05621", label=f"Test - {name}")
    ax.set_yscale("log"); ax.set_xticks([1, 2, 3]); ax.set_ylim(0.3, 60)
    t3 = r[(r.degree == 3) & (r.model == "No regularisation")].train_MSE.iloc[0]
    if t3 < 0.3:   # degree 3 has more features than training rows -> it memorises the data
        ax.annotate(f"train MSE = {t3:.0e}\n(memorised the data)", xy=(3, 0.3), xytext=(2.3, 0.45),
                    arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.set_xlabel("Polynomial degree"); ax.set_ylabel("MSE (log scale)")
    ax.set_title("Overfitting: home goals, polynomial regression"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "05_overfitting_polynomial.png"); plt.close()
    return r


def main():
    train, test, feats = split()
    Xtr, Xte = train[feats].to_numpy(), test[feats].to_numpy()
    rows, preds = [], {}
    for target, label in [("FTHG", "Home goals"), ("FTAG", "Away goals")]:
        ytr, yte = train[target].to_numpy(), test[target].to_numpy()
        for name, model in make_models().items():
            model.fit(Xtr, ytr)
            p = model.predict(Xte)
            preds[(target, name)] = p
            rows.append({"target": label, "model": name,
                         "MSE": mean_squared_error(yte, p), "MAE": mean_absolute_error(yte, p),
                         "R2": r2_score(yte, p)})
    res = pd.DataFrame(rows).round(4)
    res.to_csv(RES / "regression_results.csv", index=False)
    print(res.to_string(index=False))

    # R^2 comparison chart
    piv = res.pivot(index="model", columns="target", values="R2").drop("Baseline (mean)")
    ax = piv.plot(kind="barh", figsize=(7, 4), color=["#c05621", "#2b6cb0"])
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Test R² (2025/26 season)")
    ax.set_title("Goals regression - test R²"); ax.set_ylabel("")
    plt.tight_layout(); plt.savefig(FIG / "06_regression_r2.png"); plt.close()

    # predicted vs actual (best model, home goals)
    best = res[(res.target == "Home goals")].sort_values("MSE").iloc[0].model
    p, y = preds[("FTHG", best)], test["FTHG"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in range(0, 7):
        if (y == g).any():
            ax.boxplot(p[y == g], positions=[g], widths=0.5)
    ax.plot([0, 6], [0, 6], "--", color="grey", lw=0.8, label="perfect prediction")
    ax.set_xlabel("Actual home goals"); ax.set_ylabel("Predicted home goals")
    ax.set_title(f"{best}: predicted vs actual"); ax.legend()
    plt.tight_layout(); plt.savefig(FIG / "07_pred_vs_actual_goals.png"); plt.close()

    od = overfitting_demo(Xtr, train.FTHG.to_numpy(), Xte, test.FTHG.to_numpy())
    od.round(4).to_csv(RES / "overfitting_demo.csv", index=False)
    print("\nOverfitting demo (home goals):\n", od.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
