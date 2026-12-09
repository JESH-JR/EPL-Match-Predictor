"""Step 4 - Unsupervised learning.

PCA   : how many directions really carry the 22 match features? (eigen-decomposition of covariance)
K-means: cluster every team-season by playing profile (goals, shots, shots conceded, corners, possession).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from config import RES, FIG, TEST_SEASON, RANDOM_STATE, season_label
from data_utils import split, load_matches
from features import to_long

STYLE = ["GF", "GA", "Shots", "SoT", "ShotsAg", "SoTAg", "Corners", "Poss"]
K = 4


def run_pca(train, feats):
    X = StandardScaler().fit_transform(train[feats])
    # PCA "by hand": eigenvectors of the covariance matrix ...
    cov = np.cov(X, rowvar=False)
    eigval, _ = np.linalg.eigh(cov)
    eigval = eigval[::-1]
    # ... matches sklearn
    pca = PCA().fit(X)
    assert np.allclose(eigval, pca.explained_variance_, rtol=1e-6)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90 = int(np.searchsorted(cum, 0.90) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(range(1, len(cum) + 1), pca.explained_variance_ratio_, color="#2b6cb0", label="per component")
    axes[0].plot(range(1, len(cum) + 1), cum, "o-", color="#c05621", label="cumulative")
    axes[0].axhline(0.9, ls="--", color="grey", lw=0.8)
    axes[0].set_xlabel("Principal component"); axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title(f"PCA: {n90} of {len(feats)} components keep 90% variance"); axes[0].legend()

    Z = pca.transform(X)[:, :2]
    for r, c, lab in [("H", "#2b6cb0", "Home win"), ("D", "#a0aec0", "Draw"), ("A", "#c05621", "Away win")]:
        mk = (train.FTR == r).to_numpy()
        axes[1].scatter(Z[mk, 0], Z[mk, 1], s=6, alpha=0.4, color=c, label=lab)
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    axes[1].set_title("Matches in first 2 PCs (heavy overlap = hard problem)")
    axes[1].legend(markerscale=3)
    plt.tight_layout(); plt.savefig(FIG / "08_pca.png"); plt.close()

    load = pd.Series(pca.components_[0], index=feats).sort_values()
    print(f"PCA: {n90} components keep 90% of variance; PC1 explains {pca.explained_variance_ratio_[0]:.1%}")
    print("PC1 strongest loadings:", ", ".join(f"{k} ({v:+.2f})" for k, v in
                                              pd.concat([load.head(2), load.tail(2)]).items()))
    return n90


def team_seasons():
    df = load_matches()
    long = to_long(df)
    ts = long.groupby(["Season", "Team"])[STYLE + ["Pts"]].mean().reset_index()
    return ts


def run_kmeans(ts):
    X = StandardScaler().fit_transform(ts[STYLE])
    ks = range(2, 9)
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))

    km = KMeans(n_clusters=K, n_init=20, random_state=RANDOM_STATE).fit(X)
    ts["Cluster"] = km.labels_
    # name clusters by average points per game (best -> worst)
    order = ts.groupby("Cluster").Pts.mean().sort_values(ascending=False).index
    names = ["Dominant attackers", "Ball-playing upper half", "Compact low-block", "Under pressure"]
    ts["Style"] = ts.Cluster.map(dict(zip(order, names)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].plot(list(ks), inertia, "o-", color="#2b6cb0", label="inertia (elbow)")
    ax2 = axes[0].twinx(); ax2.plot(list(ks), sil, "s--", color="#c05621", label="silhouette")
    axes[0].axvline(K, ls=":", color="grey"); axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia"); ax2.set_ylabel("Silhouette"); ax2.grid(False)
    axes[0].set_title("Choosing k")

    Z = PCA(2).fit_transform(X)
    colors = dict(zip(names, ["#2b6cb0", "#38a169", "#d69e2e", "#c05621"]))
    for n in names:
        mk = (ts.Style == n).to_numpy()
        axes[1].scatter(Z[mk, 0], Z[mk, 1], s=25, alpha=0.75, color=colors[n], label=n)
    last = (ts.Season == TEST_SEASON).to_numpy()
    for i in np.where(last)[0]:
        axes[1].annotate(ts.Team.iloc[i], Z[i], fontsize=6, alpha=0.9)
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    axes[1].set_title(f"K-means team styles (all team-seasons, {season_label(TEST_SEASON)} labelled)")
    axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "09_kmeans_team_styles.png"); plt.close()

    profile = ts.groupby("Style")[STYLE + ["Pts"]].mean().loc[names].round(2)
    profile["Team-seasons"] = ts.Style.value_counts()[names]
    profile.to_csv(RES / "cluster_profiles.csv")
    ts.sort_values(["Season", "Pts"], ascending=[True, False]).round(3).to_csv(
        RES / "team_season_clusters.csv", index=False)
    print("\nCluster profiles (per-game averages):\n", profile.to_string())
    print(f"\n{season_label(TEST_SEASON)} clusters:")
    cur = ts[ts.Season == TEST_SEASON].sort_values("Pts", ascending=False)
    for n in names:
        print(f"  {n}: {', '.join(cur[cur.Style == n].Team)}")


def main():
    train, _, feats = split()
    run_pca(train, feats)
    run_kmeans(team_seasons())


if __name__ == "__main__":
    main()
