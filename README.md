# ⚽ Premier League Match Predictor

Predicts **Home win / Draw / Away win** and **goals** for Premier League matches from each team's recent form, using 3,180 matches (2018/19 → Dec 2026). Built with Python and scikit-learn as an applied project on top of my *Introduction to Machine Learning* course (23EEE213). Every algorithm in the syllabus is used somewhere in this project, and logistic regression is also written from scratch with gradient descent.

**Headline:** on the unseen 2025/26 season, logistic regression picks the right result **52.3%** of the time (always guessing "home win" gets 42.4%), and its probabilities are well calibrated.

---

## How it works

```
ESPN match data ─► rolling form features ─► EDA ─► regression (goals)
  (3,180 games)      (24 per match,          │     PCA + K-means (team styles)
                      leak-free)             │     7 classifiers (H/D/A)
                                             │     softmax regression from scratch
                                             └──► best models ─► Streamlit app
```

**Features (24 per match).** For both the home and away team:
- Averages over the **previous 5 games**: goals for/against, shots, shots on target, shots and shots on target conceded, corners, possession, points.
- Averages over the **previous 19 games**: points, goals for, goals against.

Every feature is computed with `shift(1)` before the rolling mean, so a match's own result can never leak into its features.

**Split.** Train on 2018/19–2024/25 (2,565 matches), test on the full 2025/26 season (375 matches). Hyper-parameters are tuned only on the training seasons with `TimeSeriesSplit`. Nothing is shuffled, so the model never sees the future.

## Syllabus → project map

| IML topic | Where it's used | Script |
|---|---|---|
| Data & preprocessing, normalisation | Rolling form features, `StandardScaler` | `features.py` |
| Training/testing, train/test error | Time-based split, train vs test MSE | all |
| PCA (eigenvalues of the covariance matrix) | Eigen-decomposition by hand, checked against sklearn | `unsupervised.py` |
| Linear & polynomial regression, overfitting, regularisation | Goals regression; degree 1→3 overfitting demo; Ridge | `regression.py` |
| SVR, random forest regressor | Goals regression | `regression.py` |
| Regression metrics (MSE, MAE, R²) | Model comparison | `regression.py` |
| Logistic regression, naive Bayes, KNN, SVM, decision tree, neural network | H/D/A classification | `classification.py` |
| Classification metrics (confusion matrix, accuracy, F1, log loss) | Model comparison + calibration | `classification.py` |
| Gradient descent, learning rate, batch vs SGD | Softmax regression from scratch in NumPy | `softmax_gd.py` |
| K-means clustering | Team playing-style clusters | `unsupervised.py` |

## Results

### Classification: Home / Draw / Away (test season 2025/26)

| Model | Accuracy | Macro F1 | Log loss ↓ |
|---|---|---|---|
| **Logistic Regression** | **52.3%** | **0.394** | **1.029** |
| Random Forest | 50.1% | 0.375 | 1.036 |
| SVM (RBF) | 49.6% | 0.370 | 1.037 |
| Neural Network (MLP) | 49.9% | 0.378 | 1.043 |
| Decision Tree | 49.1% | 0.359 | 1.045 |
| KNN (k = 100) | 47.5% | 0.355 | 1.047 |
| Naive Bayes | 46.1% | 0.376 | 1.468 |
| *Benchmark: class frequencies* | 42.4% | 0.199 | 1.087 |
| *Benchmark: always "Home win"* | 42.4% | 0.199 | 3.981 |

![classifiers](results/figures/10_classifier_logloss.png)
![confusion](results/figures/11_confusion_matrices.png)

**What I learned**
- **The simplest model won.** With ~2,560 noisy training matches, a strongly regularised linear model (C = 0.003) beats random forests and neural networks. More complex models just fit noise.
- **No model predicts draws.** A draw is rarely the *single most likely* outcome, so argmax never picks it, even though draws are 23% of matches. Naive Bayes predicts a few, but its "independent features" assumption fails badly here (shots and shots on target are highly correlated), which wrecks its log loss.
- **Probabilities matter more than accuracy.** Logistic regression's predicted probabilities are well calibrated (see `12_calibration.png`): when it says 45%, the event happens about 45% of the time.

### Regression: goals

| Model | Home goals MSE | Home R² | Away goals MSE | Away R² |
|---|---|---|---|---|
| Baseline (mean) | 1.370 | 0.00 | 1.184 | −0.01 |
| Linear Regression | **1.281** | **0.065** | 1.158 | 0.016 |
| Polynomial (deg 2) + Ridge | 1.323 | 0.034 | 1.204 | −0.023 |
| SVR (RBF) | 1.300 | 0.050 | 1.193 | −0.014 |
| Random Forest | 1.298 | 0.052 | **1.137** | **0.034** |

Low R² is expected: goals are close to a Poisson process, so most of the variance is luck. The models get the *expected* goals right but can't predict a 4–0.

![overfitting](results/figures/05_overfitting_polynomial.png)

Overfitting demo: a degree-3 polynomial has 2,925 features for 2,565 training rows, so it memorises the data (train MSE ≈ 0) and its test MSE jumps to 26. Ridge regularisation keeps it under control.

### Gradient descent from scratch

Softmax regression in NumPy:

$$P(y=k\mid x)=\frac{e^{w_k^\top x+b_k}}{\sum_j e^{w_j^\top x+b_j}},\qquad
J(W)=-\frac{1}{m}\sum_i \log P(y_i\mid x_i)+\frac{\lambda}{2}\lVert W\rVert^2$$

$$\nabla_W J=\frac{1}{m}X^\top(\hat{Y}-Y)+\lambda W,\qquad W\leftarrow W-\eta\,\nabla_W J$$

![gd](results/figures/13_gradient_descent_loss.png)

- η = 0.01 is slow, η = 0.1 converges smoothly, and η = 1.0 drops fast at first, then settles at a *higher* loss because it overshoots.
- Mini-batch SGD (batch 64) reaches the same loss in about 100 epochs.
- Weights match sklearn's `LogisticRegression` with the same λ to within **0.0024**.

### PCA and K-means team styles

- PCA: **11 of 24** components keep 90% of the variance. PC1 is basically "home strength minus away strength".
- K-means (k = 4) on per-season team averages, including possession:

| Cluster | Goals for | Goals against | Possession | Pts/game | 2025/26 teams |
|---|---|---|---|---|---|
| Dominant attackers | 2.02 | 0.95 | 58.6% | 2.04 | Arsenal, Man City |
| Ball-playing upper half | 1.48 | 1.41 | 50.6% | 1.43 | Liverpool, Chelsea, Man Utd, Villa, Newcastle, Brighton… |
| Compact low-block | 1.23 | 1.41 | 39.9% | 1.26 | Everton, Crystal Palace, Sunderland |
| Under pressure | 1.02 | 1.87 | 41.7% | 0.86 | West Ham, Wolves, Burnley |

![kmeans](results/figures/09_kmeans_team_styles.png)

## Run it

```bash
pip install -r requirements.txt
python src/download_data.py        # optional: refresh data (ESPN public scoreboard feed)
python src/run_all.py              # features -> EDA -> models -> figures (~30 s)
streamlit run app/streamlit_app.py # pick two teams, get H/D/A probabilities + expected goals
```

## Project structure

```
EPL-Match-Predictor/
├── app/streamlit_app.py      # interactive predictor + results dashboard
├── data/raw/                 # epl_matches_espn.csv (one row per match)
├── data/processed/           # matches.csv (features), latest_form.csv (for the app)
├── models/model_bundle.joblib
├── results/                  # CSV results + figures/ (13 plots)
└── src/
    ├── config.py             # paths, seasons, window sizes
    ├── download_data.py      # ESPN scoreboard -> CSV
    ├── features.py           # cleaning + leak-free rolling features
    ├── eda.py                # 4 exploratory plots
    ├── regression.py         # goals regression + overfitting demo
    ├── unsupervised.py       # PCA + K-means
    ├── classification.py     # 7 classifiers, tuning, metrics
    ├── softmax_gd.py         # softmax regression from scratch
    ├── train_final.py        # retrain best models on all data
    └── run_all.py
```

## Limitations and next steps
- No player-level information (injuries, transfers, line-ups), which is the biggest missing signal.
- Promoted teams start with no Premier League history, so their first few games are dropped.
- Next: add xG data, Elo ratings, a Poisson goals model, and a Monte Carlo season simulator (title, top-4 and relegation odds).

*Data: ESPN's public scoreboard feed (match results and team stats). Personal, non-commercial learning project.*
