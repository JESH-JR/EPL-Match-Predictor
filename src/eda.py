"""Step 2 - Exploratory data analysis plots."""
import numpy as np
import matplotlib.pyplot as plt
from config import FIG, season_label
from data_utils import load_matches, FEATURES


def main():
    df = load_matches()

    # 1. Result share per season (home advantage trend)
    share = df.groupby("Season").FTR.value_counts(normalize=True).unstack()[["H", "D", "A"]]
    ax = share.plot(kind="bar", stacked=True, figsize=(8, 4),
                    color=["#2b6cb0", "#a0aec0", "#c05621"], width=0.75)
    ax.set_xticklabels([season_label(s) for s in share.index], rotation=0)
    ax.set_ylabel("Share of matches")
    ax.set_title("Match results by season")
    ax.legend(["Home win", "Draw", "Away win"], loc="upper right", ncol=3, fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "01_results_by_season.png"); plt.close()

    # 2. Goals distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0, 9) - 0.5
    ax.hist(df.FTHG, bins=bins, alpha=0.7, label=f"Home goals (mean {df.FTHG.mean():.2f})", color="#2b6cb0")
    ax.hist(df.FTAG, bins=bins, alpha=0.6, label=f"Away goals (mean {df.FTAG.mean():.2f})", color="#c05621")
    ax.set_xlabel("Goals in match"); ax.set_ylabel("Matches"); ax.set_title("Goals per team per match")
    ax.legend(); plt.tight_layout(); plt.savefig(FIG / "02_goals_distribution.png"); plt.close()

    # 3. Feature correlation heatmap
    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(FEATURES, fontsize=7)
    ax.grid(False); fig.colorbar(im, shrink=0.8); ax.set_title("Feature correlations")
    plt.tight_layout(); plt.savefig(FIG / "03_feature_correlation.png"); plt.close()

    # 4. Does form predict the result? Home-minus-away points form vs outcome
    diff = df["H_Pts_f19"] - df["A_Pts_f19"]
    bins = np.linspace(-2, 2, 9)
    grp = df.groupby(np.digitize(diff, bins)).FTR.value_counts(normalize=True).unstack().fillna(0)
    centers = [(bins[max(i - 1, 0)] + bins[min(i, len(bins) - 1)]) / 2 for i in grp.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    for r, c, lab in [("H", "#2b6cb0", "Home win"), ("D", "#718096", "Draw"), ("A", "#c05621", "Away win")]:
        ax.plot(centers, grp[r], marker="o", color=c, label=lab)
    ax.set_xlabel("Home pts/game minus Away pts/game (last 19 games)")
    ax.set_ylabel("Probability"); ax.set_title("Stronger recent form -> more wins")
    ax.legend(); plt.tight_layout(); plt.savefig(FIG / "04_form_vs_result.png"); plt.close()

    print("Home win %:", round(100 * (df.FTR == "H").mean(), 1),
          "| Draw %:", round(100 * (df.FTR == "D").mean(), 1),
          "| Away win %:", round(100 * (df.FTR == "A").mean(), 1))
    print("Saved 4 EDA figures")


if __name__ == "__main__":
    main()
