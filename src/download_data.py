"""Download Premier League match results + team stats from ESPN's public scoreboard feed.

Run:  python src/download_data.py
Re-run any time to add the latest matches of the current season.
Writes data/raw/epl_matches_espn.csv (one row per completed match).
"""
import csv
import json
import time
import urllib.request
from datetime import date
from config import RAW

URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={ym}&limit=500"
FIELDS = ["EventID", "Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
          "HS", "AS", "HST", "AST", "HC", "AC", "HPoss", "APoss", "HF", "AF"]


def months(start=(2018, 8)):
    y, m = start
    today = date.today()
    while (y, m) <= (today.year, today.month):
        yield f"{y}{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def stat(team, name):
    for s in team.get("statistics", []):
        if s["name"] == name:
            return s["displayValue"]
    return ""


def fetch(ym):
    req = urllib.request.Request(URL.format(ym=ym), headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except Exception as e:
            print(f"  retry {ym}: {e}")
            time.sleep(1)
    return {"events": []}


def main():
    events = {}
    for ym in months():
        for e in fetch(ym).get("events", []):
            events[e["id"]] = e
        print(f"  {ym}: {len(events)} matches so far", end="\r")
    rows = []
    for e in events.values():
        c = e["competitions"][0]
        if not c["status"]["type"]["completed"]:
            continue
        h = next(t for t in c["competitors"] if t["homeAway"] == "home")
        a = next(t for t in c["competitors"] if t["homeAway"] == "away")
        y, m = int(e["date"][:4]), int(e["date"][5:7])
        sy = y if m >= 8 else y - 1                      # season runs Aug -> May
        hg, ag = int(h["score"]), int(a["score"])
        rows.append([e["id"], f"{sy % 100:02d}{(sy + 1) % 100:02d}", e["date"][:10],
                     h["team"]["displayName"], a["team"]["displayName"], hg, ag,
                     "H" if hg > ag else "A" if ag > hg else "D",
                     stat(h, "totalShots"), stat(a, "totalShots"), stat(h, "shotsOnTarget"), stat(a, "shotsOnTarget"),
                     stat(h, "wonCorners"), stat(a, "wonCorners"), stat(h, "possessionPct"), stat(a, "possessionPct"),
                     stat(h, "foulsCommitted"), stat(a, "foulsCommitted")])
    rows.sort(key=lambda r: (r[2], r[0]))
    out = RAW / "epl_matches_espn.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"\nSaved {len(rows)} completed matches -> {out}")


if __name__ == "__main__":
    main()
