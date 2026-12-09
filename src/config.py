"""Paths and settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = RES / "figures"
MODELS = ROOT / "models"
for p in (RAW, PROC, RES, FIG, MODELS):
    p.mkdir(parents=True, exist_ok=True)

# football-data.co.uk season codes: "1819" = 2018/19
SEASONS = ["1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
TRAIN_SEASONS = ["1819", "1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"
CURRENT_SEASON = "2627"          # in progress; used only for the app's latest form

FORM_N = 5    # short-term form window (matches)
LONG_N = 19   # long-term strength window (half a season)
RANDOM_STATE = 42


def season_label(code: str) -> str:
    return f"20{code[:2]}/{code[2:]}"
