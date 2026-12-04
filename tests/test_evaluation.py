import numpy as np
import pandas as pd

from src.evaluation.season_2025 import counted, group_means, longest_run, real_cost, real_counting
from src.optimization.problem import HOME, LODGING_PER_WEEK, ROOT, Problem, travel_cost


def problem(rows):
    cols = ["key", "start_week", "n_weeks", "duration_weeks", "lat", "lon", "mandatory", "eligible"]
    return Problem(pd.DataFrame(rows, columns=cols), budget=0)


def test_counted_takes_all_mandatory_and_only_the_best_others():
    value = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    other = [False] + [True] * 9
    assert counted(list(range(10)), value, other, 7) == 1 + sum([90, 80, 70, 60, 50, 40, 30])


def test_real_season_counting_rule():
    # mandatory: in main draw without direct entry / not in it, no direct entry / direct entry, skipped
    mandatory = np.array([True, True, True, False])
    other, slots = real_counting(mandatory, in_main=np.array([True, False, False, True]),
                                 direct=np.array([False, False, True, True]))
    assert other.tolist() == [False, True, True, True]  # a main-draw result must count, with no extra slot
    assert slots == 8  # only the second event adds one


def test_yardstick_by_hand():
    keys = pd.read_csv(ROOT / "data/processed/tournaments.csv").key
    m56 = ["Monte Carlo Masters", "Paris Masters"]

    def row(key, rank, result="F", entry=None, no_points=False):
        return {"key": key, "rank": rank, "result": result, "entry": entry, "no_points": no_points}

    main = [row(k, rank) for k in keys for rank in (45, 80) for _ in range(10) if not (k in m56 and rank == 80)]
    main += [row("Wimbledon", 45, "W", entry="Q"),  # came through qualifying: not a direct entry
             row("Wimbledon", 45, "R128", entry="WC", no_points=True),  # wild card out first: 0
             row("Paris Masters", 80, "W")]
    outcomes = [{"key": k, "rank": 80, "qualified": False, "last_round_loss": True,
                 "second_round_loss": False, "rounds_advanced": np.nan} for k in keys for _ in range(10)]
    g = group_means(pd.DataFrame(main), pd.DataFrame(outcomes)).set_index(["band", "route", "group"])

    slam = g.loc[("31-60", "direct", "GS")]
    assert slam.n_2025 == 41 and slam.mean_2025 == round(40 * 1300 / 41, 2)  # F = 1300, plus the zero
    assert g.loc[("31-60", "qualifying", "GS")].mean_2025 == 16  # last-round loss
    thin = g.loc[("61-100", "direct", "M56")]  # one result in this band: both bands are pooled
    assert thin.pooled == "bands" and thin.n_2025 == 21 and thin.mean_2025 == round((20 * 650 + 1000) / 21, 2)


def test_real_route_is_priced_at_the_city_the_event_moved_to():
    athens, belgrade = (37.98, 23.73), (44.79, 20.45)
    p = problem([["Belgrade", 1, 1, 1, *belgrade, False, True]])
    cities = pd.DataFrame({"lat": [athens[0], 50.85], "lon": [athens[1], 4.35]}, index=["Athens", "Brussels"])
    assert real_cost(p, [0], cities) == 2 * travel_cost(HOME, athens) + LODGING_PER_WEEK
    assert p.events.lat.iat[0] == belgrade[0]  # the model's own table is untouched


def test_longest_run_of_weeks():
    p = problem([[str(w), w, 1, 1, *HOME, False, True] for w in (1, 2, 3, 5, 6)])
    assert longest_run(p, [0, 1, 2, 3, 4]) == 3 and longest_run(p, []) == 0
