import random

import pandas as pd

from src.data.players import players_in_band
from src.optimization.problem import HOME, LODGING_PER_WEEK, Problem, load_problem
from src.optimization.solvers import anneal, greedy, milp


def events(rows):
    cols = ["key", "points", "start_week", "n_weeks", "duration_weeks", "lat", "lon", "mandatory", "slam", "eligible"]
    return pd.DataFrame(rows, columns=cols)


def at_home(key, points, week, weeks=1, mandatory=False, eligible=True, slam=False):
    return [key, points, week, weeks, weeks, *HOME, mandatory, slam, eligible]


def test_five_events_by_hand():
    # all at home, so cost is lodging only; money for three event-weeks
    p = Problem(events([at_home("a", 50, 1), at_home("b", 60, 1), at_home("long", 90, 2, weeks=2),
                        at_home("d", 40, 4), at_home("closed", 999, 5, eligible=False)]),
                budget=3 * LODGING_PER_WEEK)
    # b + long = 150 beats b + d = 100 and a + long = 140; a and b share a week
    assert [p.events.key.iat[i] for i in milp(p)] == ["b", "long"]


def test_empty_plan_when_nothing_is_affordable():
    p = Problem(events([at_home("a", 50, 1)]), budget=0)
    assert milp(p) == [] and greedy(p) == [] and anneal(p) == []


def test_slam_is_played_even_when_something_else_pays_more():
    rows = [at_home("slam", 10, 1, slam=True, mandatory=True), at_home("rich", 100, 1)]
    p = Problem(events(rows), budget=LODGING_PER_WEEK)
    assert milp(p) == [0] and greedy(p) == [0]
    p.budget = 0
    assert milp(p) is None and greedy(p) is None and anneal(p) is None


def test_counting_and_fatigue():
    p = Problem(events([at_home(f"w{w}", 10, w) for w in range(1, 11)]), budget=1e9)
    plan = milp(p)
    assert len(plan) == 7 and not p.violations(plan)  # only 7 non-mandatory results count
    assert "fatigue" in p.violations([0, 1, 2, 3, 4])
    p.events.loc[9, ["mandatory", "eligible"]] = [True, False]
    assert p.other_slots == 8  # a mandatory event the player cannot enter frees a slot


def test_milp_matches_brute_force():
    rng = random.Random(1)
    for _ in range(40):
        rows = [[f"e{i}", rng.randint(1, 100), rng.randint(2, 9), n, n + (rng.random() < 0.2),
                 rng.uniform(-40, 55), rng.uniform(-100, 140), slam or rng.random() < 0.2, slam, rng.random() < 0.9]
                for i in range(9) for n in [rng.choice([1, 1, 2])] for slam in [rng.random() < 0.15]]
        table = events(rows).assign(qualifying=[rng.random() < 0.3 for _ in rows],
                                    extra_lodging=[rng.choice([0, 600]) for _ in rows])
        p = Problem(table, budget=rng.uniform(0, 60_000), max_weeks=rng.choice([2, 4]),
                    require_masters=rng.random() < 0.5)
        plans = ([i for i in range(9) if mask >> i & 1] for mask in range(2 ** 9))
        feasible = [p.points(s) for s in plans if not p.violations(s)]
        plan = milp(p)
        if not feasible:
            assert plan is None and greedy(p) is None and anneal(p) is None
            continue
        best = max(feasible)
        assert not p.violations(plan)
        assert p.points(plan) == best
        cheapest = min(p.cost(s) for s in ([i for i in range(9) if m >> i & 1] for m in range(2 ** 9))
                       if not p.violations(s) and p.points(s) == best)
        assert abs(p.cost(plan) - cheapest) < 0.01
        g = greedy(p)  # may miss a plan only if the required events themselves do not fit
        assert not p.violations(g) and p.points(g) <= best
        a = anneal(p)
        assert not p.violations(a) and p.points(a) == best  # small enough that SA always finds the optimum
        assert p.points(a) >= p.points(g)  # starts from greedy


def test_milp_matches_brute_force_when_counting_binds():
    rng = random.Random(2)
    for _ in range(5):
        rows = [at_home(f"e{i}", rng.randint(1, 100), i + 1, mandatory=i < 2) for i in range(12)]
        p = Problem(events(rows), budget=rng.uniform(15, 25) * LODGING_PER_WEEK, max_weeks=12)
        plans = ([i for i in range(12) if mask >> i & 1] for mask in range(2 ** 12))
        assert p.points(milp(p)) == max(p.points(s) for s in plans if not p.violations(s))
        assert len(milp(p)) <= 2 + 7 < 12


def test_qualifying_takes_an_other_slot_and_is_not_required():
    rows = [at_home("slam", 10, 1, slam=True, mandatory=True), at_home("other", 10, 2)]
    p = Problem(events(rows).assign(qualifying=[True, False], extra_lodging=[500.0, 0.0]), budget=1e9)
    assert p.required == [] and p.other_slots == 8 and p.as_other.tolist() == [True, True]
    assert p.cost([0]) == LODGING_PER_WEEK + 500


def test_grand_slam_qualifying_adds_the_week_before():
    direct = load_problem(45, 0, via_qualifying=set()).events.set_index("key")
    via = load_problem(45, 0, via_qualifying={"Wimbledon", "Dubai"}).events.set_index("key")
    assert via.start_week["Wimbledon"] == direct.start_week["Wimbledon"] - 1
    assert via.duration_weeks["Wimbledon"] == direct.duration_weeks["Wimbledon"] + 1
    assert via.start_week["Dubai"] == direct.start_week["Dubai"] and via.extra_lodging["Dubai"] > 0
    assert via.points["Dubai"] == via.qual_expected_points["Dubai"] < direct.points["Dubai"]


def test_qualifying_is_never_worth_more_than_direct_entry():
    direct = load_problem(80, 0, via_qualifying=set()).events.set_index("key")
    via = load_problem(80, 0, via_qualifying=set(direct.index)).events.set_index("key")
    assert (direct.qual_expected_points > direct.points).any()  # the cap has something to do
    assert (via.points == direct[["points", "qual_expected_points"]].min(axis=1)).all()


def test_cheapest_of_the_equally_good_plans():
    far = ["far", 10, 1, 1, 1, -33.9, 151.2, False, False, True]
    p = Problem(events([far, at_home("near", 10, 1)]), budget=1e9)
    assert milp(p) == [1] and anneal(p) == [1]


def test_greedy_skips_events_worth_nothing():
    p = Problem(events([at_home("nothing", 0, 1), at_home("some", 10, 2)]), budget=1e9)
    assert greedy(p) == [1]


def test_cincinnati_counts_two_weeks_of_fatigue():
    cincinnati = ["cincy", 10, 5, 1, 2, *HOME, False, False, True]  # blocks week 5, played in 4 and 5
    rows = [at_home("w2", 10, 2), at_home("w3", 10, 3), cincinnati, at_home("w6", 10, 6)]
    p = Problem(events(rows), budget=1e9)
    assert "fatigue" in p.violations([0, 1, 2, 3])
    assert len(milp(p)) == 3


def test_real_2025_instance():
    p = load_problem(45, 120_000)
    names = set(p.events.key[p.required])
    assert p.events.slam.sum() == 4 and p.events.mandatory.sum() == 12
    assert "Wimbledon" in names and "Paris Masters" not in names  # rank 45 misses the Paris cut-off
    assert p.other_slots == 8
    plan = milp(p)
    assert not p.violations(plan) and set(p.required) <= set(plan)


def test_study_players_exclude_commitment_players():
    band = players_in_band(31, 60)
    assert len(band) and band["rank"].between(31, 60).all()
    # ranks 1-60 minus the 30 commitment players: fails if the filter is dropped
    assert len(players_in_band(1, 60)) == 30
