import pandas as pd

from src.data.tournaments import ROOT, build

# events that moved after the pre-season calendar was published: calendar name -> 2025 results name
MOVED = {"Antwerp": "Brussels", "Belgrade": "Athens"}


def test_tournament_table():
    t = build()
    assert t.category.value_counts().to_dict() == {"250": 30, "500": 16, "M1000": 9, "GS": 4}
    assert t.mandatory.sum() == 4 + 8
    assert t.key.is_unique
    assert t.lat.between(-60, 70).all() and t.lon.between(-180, 180).all()
    # mandatory events must not block each other, or the counting rule cannot be satisfied
    m = t[t.mandatory].sort_values("start_week")
    assert (m.start_week.to_numpy()[1:] >= (m.start_week + m.n_weeks).to_numpy()[:-1]).all()


def test_transcription_against_played_season():
    """Checks the hand-typed calendar only; build() itself never reads 2025 results."""
    t = build()
    m = pd.read_csv(ROOT / "data/raw/sackmann/atp/atp_matches_2025.csv")
    info = m[m.tourney_level.isin(["G", "M", "A"])].groupby("tourney_name")[["surface", "tourney_date"]].first()
    played = info.loc[t.key.replace(MOVED)]
    assert (played.surface.to_numpy() == t.surface.to_numpy()).all()
    monday = pd.to_datetime(t.monday)
    gap = (pd.to_datetime(played.tourney_date.astype(str)).to_numpy() - monday.to_numpy())
    # tourney_date is not always the first day; Cincinnati is deliberately shifted one week
    assert (abs(pd.Series(gap).dt.days) <= 7).all()


def test_build_never_reads_match_results(monkeypatch):
    read = pd.read_csv

    def guarded(path, *args, **kwargs):
        assert "atp_matches" not in str(path), "planning data must not come from results"
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded)
    build()
