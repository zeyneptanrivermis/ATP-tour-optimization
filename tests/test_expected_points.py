import pandas as pd
import pytest

from src.features.expected_points import (HISTORY, SEASON, build, load, past_category, qualifying_outcomes,
                                          qualifying_points, results)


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


def test_wild_card_gets_nothing_for_a_first_match_loss_at_masters():
    m = pd.DataFrame([match("R64", 1, 2), match("R64", 3, 4), match("R32", 1, 3)]).assign(tourney_level="M")
    m.loc[m.loser_id == 2, "loser_entry"] = "WC"
    m.loc[m.loser_id == 3, "loser_entry"] = "WC"  # lost after winning a match: keeps the points
    r = results(m).set_index("player")
    assert r.no_points.to_dict() == {1: False, 2: True, 3: False, 4: False}


def test_qualifying_points_by_hand():
    # qualified then won one main match; lost last round; lost first round; lucky loser out in R32
    o = pd.DataFrame({"qualified": [True, False, False, False], "last_round_loss": [False, True, False, True],
                      "second_round_loss": [False] * 4, "rounds_advanced": [1, None, None, 0]})
    assert qualifying_points(o, "500").tolist() == [25 + 50, 13, 0, 13 + 0]
    assert qualifying_points(o, "M96").tolist() == [20 + 30, 10, 0, 10 + 10]


def test_qualifying_outcomes_from_matches():
    def q(rnd, winner, loser):
        return {"year": 2024, "tourney_id": "x", "round": rnd, "winner_id": winner, "loser_id": loser,
                "winner_rank": winner, "loser_rank": loser}

    qual = pd.DataFrame([q("Q1", 1, 2), q("Q1", 3, 4), q("Q2", 1, 3)])
    res = pd.DataFrame({"year": [2024], "tourney_id": ["x"], "event": ["x"], "group": ["250"],
                        "player": [1], "rounds_advanced": [2]})
    o = qualifying_outcomes(qual, res).set_index("player")
    assert o.qualified[1] and o.last_round_loss[3] and not o.last_round_loss[2]
    assert o.rounds_advanced[1] == 2 and pd.isna(o.rounds_advanced[3])


def test_direct_expectation_leaves_out_qualifiers():
    history = [match("F", 31 + i, 46 + i, event="s250") for i in range(15)]
    qualifiers = [match("F", 31 + i, 46 + i, event="s250", year=2023) | {"winner_entry": "Q", "loser_entry": "LL"}
                  for i in range(15)]
    out = build(pd.DataFrame([tournament("s250", "250", 28)]), pd.DataFrame(history + qualifiers))
    assert out[out.band == "31-60"].n_samples.iat[0] == 30  # not 60


def test_second_round_loss_exists_only_with_three_qualifying_rounds():
    def q(rnd, winner, loser):
        return {"year": 2024, "tourney_id": "x", "round": rnd, "winner_id": winner, "loser_id": loser,
                "winner_rank": winner, "loser_rank": loser}

    res = pd.DataFrame({"year": [2024], "tourney_id": ["x"], "event": ["x"], "group": ["GS"],
                        "player": [99], "rounds_advanced": [0]})
    o = qualifying_outcomes(pd.DataFrame([q("Q1", 1, 2), q("Q1", 3, 4), q("Q2", 1, 3), q("Q3", 5, 1)]), res)
    o = o.set_index("player")
    assert o.second_round_loss[3] and o.last_round_loss[1] and o.qualified[5]
    assert not o.second_round_loss[2] and qualifying_points(o.loc[[3]], "GS").tolist() == [8]


def test_no_leakage():
    with pytest.raises(AssertionError):
        build(pd.DataFrame([tournament("x", "250", 28)]), pd.DataFrame([match("F", 31, 46, year=SEASON)]))
