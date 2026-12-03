import pandas as pd
import pytest

from src.features.expected_points import HISTORY, SEASON, build, load, past_category, results


def match(rnd, winner, loser, year=2024, draw=32, event="x"):
    return {"year": year, "tourney_id": event, "event": event, "tourney_level": "A", "draw_size": draw,
            "round": rnd, "winner_id": winner, "loser_id": loser, "winner_rank": winner, "loser_rank": loser,
            "winner_entry": None, "loser_entry": None}


def tournament(key, category, draw_size):
    return {"key": key, "category": category, "draw_size": draw_size}


def test_round_reached_and_bye_rule():
    # players 1 and 4 have byes; 4 loses the first match played, 1 wins the title
    m = pd.DataFrame([match("R32", 2, 3), match("R16", 2, 4), match("R16", 1, 5), match("F", 1, 2)])
    got = results(m).set_index("player").result.to_dict()
    assert got == {1: "W", 2: "F", 3: "R32", 4: "R32", 5: "R32"}  # 5 also lost the first match after a bye


def test_build_by_hand():
    # band 31-60: fifteen finals (winner rank 31-45, loser 46-60) per event
    def finals(event, draw=32):
        return [match("F", 31 + i, 46 + i, draw=draw, event=event) for i in range(15)]

    history = pd.DataFrame(finals("s250") + finals("rotterdam") + finals("dallas") + finals("washington", 64))
    t = pd.DataFrame([tournament("s250", "250", 28), tournament("Rotterdam", "500", 32),
                      tournament("Dallas", "500", 32), tournament("Washington", "500", 48)])
    out = build(t, history)
    got = out[out.band == "31-60"].set_index("key")
    assert got.expected_points["s250"] == (250 + 165) / 2  # half champions, half finalists
    assert got.expected_points["Rotterdam"] == (500 + 330) / 2
    assert got.group["Washington"] == "500-48"
    assert got.n_samples["Rotterdam"] == 30  # the 250s are not mixed into the 500s
    assert got.cutoff_rank["s250"] == 59  # 95% quantile of ranks 31..60
    # Dallas was a 250 last season: its old field is ignored
    assert pd.isna(got.field_median_rank["Dallas"]) and got.cutoff_rank["Dallas"] == 59


def test_small_48_draw_group_borrows_only_48_draws():
    # 15 champions-and-finalists per event: too few 250-48 samples for a 61-70 rank, so 500-48 is pooled
    def finals(event, draw):
        return [match("F", 31 + i, 46 + i, draw=draw, event=event) for i in range(15)]

    history = pd.DataFrame(finals("winston-salem", 64)[:5] + finals("washington", 64) + finals("s250", 32))
    out = build(pd.DataFrame([tournament("Winston-Salem", "250", 48)]), history)
    got = out[out.band == "31-60"].iloc[0]
    assert got.group == "250-48+500-48" and got.n_samples == 40  # the 32-draw event is not borrowed


def test_thirteen_500s_per_past_season():
    h = pd.concat([load(y) for y in HISTORY])
    a = h[h.tourney_level == "A"].drop_duplicates("tourney_id")
    n = a[[past_category("A", e, y) == "500" for e, y in zip(a.event, a.year)]].groupby("year").size()
    assert n.to_dict() == {2022: 13, 2023: 13, 2024: 13}


def test_no_leakage():
    with pytest.raises(AssertionError):
        build(pd.DataFrame([tournament("x", "250", 28)]), pd.DataFrame([match("F", 31, 46, year=SEASON)]))
