"""Streamlit app:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from config import PROC, RES, FIG, MODELS, FORM_N, LONG_N  # noqa: E402

st.set_page_config(page_title="Premier League Match Predictor", page_icon="⚽", layout="wide")


@st.cache_resource
def load():
    bundle = joblib.load(MODELS / "model_bundle.joblib")
    form = pd.read_csv(PROC / "latest_form.csv")
    return bundle, form


bundle, form = load()
feats = bundle["features"]
team_cols = [c[2:] for c in feats if c.startswith("H_")]

st.title("⚽ Premier League Match Predictor")
st.caption(f"Classifier: **{bundle['classifier_name']}** · Goals model: **{bundle['regressor_name']}** · "
           f"trained on {bundle['trained_on_matches']} matches up to {bundle['last_match_date']}")

tab_pred, tab_models, tab_styles, tab_data = st.tabs(
    ["Predict a match", "Model comparison", "Team styles (K-means)", "Data & features"])

with tab_pred:
    teams = form.Team.tolist()
    c1, c2 = st.columns(2)
    home = c1.selectbox("Home team", teams, index=0)
    away = c2.selectbox("Away team", teams, index=1)
    if home == away:
        st.warning("Pick two different teams.")
    else:
        h = form.set_index("Team").loc[home, team_cols].add_prefix("H_")
        a = form.set_index("Team").loc[away, team_cols].add_prefix("A_")
        x = pd.DataFrame([pd.concat([h, a])])[feats]
        proba = dict(zip(bundle["classifier"].classes_, bundle["classifier"].predict_proba(x)[0]))
        hg = float(bundle["home_goals"].predict(x)[0]); ag = float(bundle["away_goals"].predict(x)[0])

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{home} win", f"{proba['H']:.0%}")
        m2.metric("Draw", f"{proba['D']:.0%}")
        m3.metric(f"{away} win", f"{proba['A']:.0%}")
        st.bar_chart(pd.DataFrame({"Probability": [proba["H"], proba["D"], proba["A"]]},
                                  index=[f"{home} win", "Draw", f"{away} win"]))
        st.markdown(f"**Expected goals (regression):** {home} {hg:.2f} – {ag:.2f} {away}")

        st.subheader("Form going into the match")
        show = form.set_index("Team").loc[[home, away], team_cols].T.round(2)
        show.index = [i.replace(f"_f{FORM_N}", f" (last {FORM_N})").replace(f"_f{LONG_N}", f" (last {LONG_N})")
                      for i in show.index]
        st.dataframe(show)
        st.caption("Football is noisy: even professional forecasters pick the right result only about half the time.")

with tab_models:
    st.subheader("Win/Draw/Loss classifiers on the unseen 2025/26 season")
    st.dataframe(pd.read_csv(RES / "classification_results.csv"), hide_index=True)
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "10_classifier_logloss.png")); c2.image(str(FIG / "11_confusion_matrices.png"))
    c1.image(str(FIG / "12_calibration.png")); c2.image(str(FIG / "13_gradient_descent_loss.png"))
    st.subheader("Goals regression")
    st.dataframe(pd.read_csv(RES / "regression_results.csv"), hide_index=True)
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "06_regression_r2.png")); c2.image(str(FIG / "05_overfitting_polynomial.png"))

with tab_styles:
    st.image(str(FIG / "09_kmeans_team_styles.png"))
    st.dataframe(pd.read_csv(RES / "cluster_profiles.csv"), hide_index=True)
    st.image(str(FIG / "08_pca.png"))

with tab_data:
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "01_results_by_season.png")); c2.image(str(FIG / "02_goals_distribution.png"))
    c1.image(str(FIG / "04_form_vs_result.png")); c2.image(str(FIG / "03_feature_correlation.png"))
