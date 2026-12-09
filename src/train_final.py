"""Step 7 - Retrain the best models on ALL matches played so far and save them for the app."""
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import RES, MODELS
from data_utils import load_matches, FEATURES
from classification import MODELS as CLF_MODELS
from regression import make_models as reg_models


def main():
    df = load_matches()
    X = df[FEATURES]

    clf_name = (RES / "best_classifier.txt").read_text().strip()
    params = json.load(open(RES / "best_params.json"))[clf_name]
    clf = Pipeline([("scale", StandardScaler()), ("clf", CLF_MODELS[clf_name][0])])
    clf.set_params(**{f"clf__{k}": v for k, v in params.items()}).fit(X, df.FTR)

    reg = pd.read_csv(RES / "regression_results.csv")
    reg = reg[reg.model != "Baseline (mean)"].groupby("model").MSE.mean().sort_values()
    reg_name = reg.index[0]
    home_reg = reg_models()[reg_name].fit(X, df.FTHG)
    away_reg = reg_models()[reg_name].fit(X, df.FTAG)

    bundle = {"classifier": clf, "classifier_name": clf_name,
              "home_goals": home_reg, "away_goals": away_reg, "regressor_name": reg_name,
              "features": FEATURES, "trained_on_matches": len(df),
              "last_match_date": str(df.Date.max().date())}
    joblib.dump(bundle, MODELS / "model_bundle.joblib")
    print(f"Saved models/model_bundle.joblib  (classifier: {clf_name}, goals: {reg_name}, "
          f"{len(df)} matches up to {bundle['last_match_date']})")


if __name__ == "__main__":
    main()
