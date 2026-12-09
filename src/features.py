"""Step 1 - Load the raw match file, clean it, and build leak-free rolling form features.

Every feature for a match uses ONLY games played before that match
(shift(1) before rolling), so the model never sees the result it predicts.

Outputs:
  data/processed/matches.csv      one row per match: 24 features + targets
  data/processed/latest_form.csv  each current team's form going into its next match (for the app)
"""
import numpy as np
import pandas as pd
from config import RAW, PROC, SEASONS, CURRENT_SEASON, FORM_N, LONG_N

# per-team stats tracked for every match
STATS = ["GF", "GA", "Shots", "SoT", "ShotsAg", "SoTAg", "Corners", "Poss", "Pts"]
LONG_STATS = ["Pts", "GF", "GA"]
TEAM_FEATS = [f"{c}_f{FORM_N}" for c in STATS] + [f"{c}_f{LONG_N}" for c in LONG_STATS]
FEATURES = [f"H_{c}" for c in TEAM_FEATS] + [f"A_{c}" for c in TEAM_FEATS]


def load_raw() -> pd.DataFrame:
    f = RAW / "epl_matches_espn.csv"
    d = pd.read_csv(f, dtype={"Season": str, "EventID": str})
    d = d[d.Season.isin(SEASONS)].dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
    d["Date"] = pd.to_datetime(d["Date"])
    for s, n in d.Season.value_counts().sort_index().items():
        print(f"  {s}: {n} matches")
    df = d.sort_values(["Date", "EventID"]).reset_index(drop=True)
    df["MatchID"] = df.index
    return df


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match (home and away rows)."""
    pts_home = np.select([df.FTR == "H", df.FTR == "D"], [3, 1], 0)
    pts_away = np.select([df.FTR == "A", df.FTR == "D"], [3, 1], 0)
    home = pd.DataFrame({
        "MatchID": df.MatchID, "Season": df.Season, "Date": df.Date, "Team": df.HomeTeam, "IsHome": 1,
        "GF": df.FTHG, "GA": df.FTAG, "Shots": df.HS, "SoT": df.HST,
        "ShotsAg": df.AS, "SoTAg": df.AST, "Corners": df.HC, "Poss": df.HPoss, "Pts": pts_home})
    away = pd.DataFrame({
        "MatchID": df.MatchID, "Season": df.Season, "Date": df.Date, "Team": df.AwayTeam, "IsHome": 0,
        "GF": df.FTAG, "GA": df.FTHG, "Shots": df.AS, "SoT": df.AST,
        "ShotsAg": df.HS, "SoTAg": df.HST, "Corners": df.AC, "Poss": df.APoss, "Pts": pts_away})
    return pd.concat([home, away]).sort_values(["Date", "MatchID"]).reset_index(drop=True)


def add_rolling(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby("Team")
    for c in STATS:   # short-term form: mean of previous 5 games
        long[f"{c}_f{FORM_N}"] = g[c].transform(
            lambda s: s.shift(1).rolling(FORM_N, min_periods=3).mean())
    for c in LONG_STATS:   # long-term strength: mean of previous 19 games
        long[f"{c}_f{LONG_N}"] = g[c].transform(
            lambda s: s.shift(1).rolling(LONG_N, min_periods=5).mean())
    return long


def build_matches(df: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    h = long[long.IsHome == 1].set_index("MatchID")[TEAM_FEATS].add_prefix("H_")
    a = long[long.IsHome == 0].set_index("MatchID")[TEAM_FEATS].add_prefix("A_")
    m = df.set_index("MatchID").join(h).join(a).reset_index()
    before = len(m)
    m = m.dropna(subset=FEATURES)
    print(f"  dropped {before - len(m)} early matches without enough history")
    return m


def latest_form(long: pd.DataFrame) -> pd.DataFrame:
    """Form of each team going INTO its next match (includes its most recent game)."""
    season = long.Season.max()
    teams = long.loc[long.Season == season, "Team"].unique()
    rows = []
    for t in sorted(teams):
        tl = long[long.Team == t]
        r = {"Team": t, "LastMatch": tl.Date.max().date()}
        for c in STATS:
            r[f"{c}_f{FORM_N}"] = tl[c].tail(FORM_N).mean()
        for c in LONG_STATS:
            r[f"{c}_f{LONG_N}"] = tl[c].tail(LONG_N).mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["season"] = season
    return out


def main():
    print("Loading raw data")
    df = load_raw()
    long = add_rolling(to_long(df))
    matches = build_matches(df, long)
    matches.to_csv(PROC / "matches.csv", index=False)
    form = latest_form(long)
    form.to_csv(PROC / "latest_form.csv", index=False)
    print(f"Saved {len(matches)} matches x {len(FEATURES)} features -> data/processed/matches.csv")
    print(f"Saved latest form for {len(form)} teams (season {long.Season.max()})")


if __name__ == "__main__":
    main()
