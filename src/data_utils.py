"""Shared helpers: load the processed table and make the time-based split."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import PROC, TRAIN_SEASONS, TEST_SEASON
from features import FEATURES

CLASSES = ["A", "D", "H"]          # sklearn sorts labels alphabetically
CLASS_NAMES = {"A": "Away win", "D": "Draw", "H": "Home win"}

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def load_matches() -> pd.DataFrame:
    return pd.read_csv(PROC / "matches.csv", parse_dates=["Date"], dtype={"Season": str})


def split(df=None):
    """Train = 2018/19-2024/25, Test = 2025/26. No shuffling: the future never leaks into training."""
    if df is None:
        df = load_matches()
    train = df[df.Season.isin(TRAIN_SEASONS)].sort_values("Date")
    test = df[df.Season == TEST_SEASON].sort_values("Date")
    return train, test, FEATURES
