"""Build data/processed/tournaments.csv for 2025 from pre-season information only.

Run: python3 -m src.data.tournaments
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/tournaments.csv"
WEEK_1 = pd.Timestamp("2024-12-30")  # Monday of ATP week 1


def build() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "data/manual/atp_2025_calendar.csv")
    t["mandatory"] = t.category.eq("GS") | (t.category.eq("M1000") & t.city.ne("Monte-Carlo"))

    # start_week/n_weeks: the weeks that block other events. duration_weeks: weeks of lodging.
    t["start_week"], t["n_weeks"] = t.week, t.duration_weeks
    # the calendar overlaps Canada and Cincinnati in week 32 and players do both: block only week 33
    cincy = t.key.eq("Cincinnati Masters")
    t.loc[cincy, ["start_week", "n_weeks"]] = [33, 1]
    t["monday"] = WEEK_1 + pd.to_timedelta((t.start_week - 1) * 7, unit="D")

    t = t.merge(pd.read_csv(ROOT / "data/manual/cities.csv"), on="city", how="left", validate="m:1")
    assert t.lat.notna().all(), f"no coordinates: {list(t.city[t.lat.isna()])}"

    cols = ["key", "city", "country", "surface", "category", "mandatory", "draw_size",
            "start_week", "n_weeks", "duration_weeks", "monday", "lat", "lon"]
    return t[cols].sort_values(["start_week", "key"]).reset_index(drop=True)


if __name__ == "__main__":
    t = build()
    t.to_csv(OUT, index=False)
    print(f"{len(t)} tournaments -> {OUT.relative_to(ROOT)}")
