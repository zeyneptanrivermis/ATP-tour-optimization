"""Checks that do not use the Problem class, so a mistake inside it cannot hide."""
import pandas as pd
import pytest

from src.optimization.problem import ROOT, load_problem, travel_cost
from src.optimization.solvers import milp

MADRID, LONDON, PARIS, MELBOURNE = (40.42, -3.70), (51.51, -0.13), (48.86, 2.35), (-37.81, 144.96)


@pytest.mark.parametrize("a, b, km", [(MADRID, LONDON, 1264), (LONDON, PARIS, 343), (MADRID, MELBOURNE, 17310)])
def test_travel_cost_against_known_distances(a, b, km):
    assert travel_cost(a, b) == pytest.approx(400 + 0.20 * km, rel=0.01)


# 90k also picks Canada and Cincinnati, the one pair that shares a week
@pytest.mark.parametrize("budget", [60_000, 90_000])
def test_real_plan_recomputed_from_the_hand_made_tables(budget):
    p = load_problem(45, budget)
    plan = milp(p)
    chosen = [p.events.key.iat[i] for i in plan]
    if budget == 90_000:
        assert {"Canada Masters", "Cincinnati Masters"} <= set(chosen)
    expected = pd.read_csv(ROOT / "data/processed/expected_points.csv")
    cutoff = expected[expected.band == "31-60"].set_index("key").cutoff_rank[chosen]
    assert (cutoff.isna() | (cutoff >= 45)).all()
    calendar = pd.read_csv(ROOT / "data/manual/atp_2025_calendar.csv").set_index("key").loc[chosen]
    cities = pd.read_csv(ROOT / "data/manual/cities.csv").set_index("city")
    calendar = calendar.sort_values(["week", "duration_weeks"])

    stops = [MADRID] + [tuple(cities.loc[c]) for c in calendar.city] + [MADRID]
    spent = sum(travel_cost(a, b) for a, b in zip(stops, stops[1:])) + 2000 * calendar.duration_weeks.sum()
    assert spent <= budget
    assert spent == pytest.approx(p.cost(plan))

    played = [w for r in calendar.itertuples() for w in range(r.week, r.week + r.duration_weeks)]
    # only Canada and Cincinnati may share a week
    assert len(played) - len(set(played)) <= int({"Canada Masters", "Cincinnati Masters"} <= set(chosen))
    assert not any(set(range(w, w + 5)) <= set(played) for w in played)

    mandatory = calendar.category.eq("GS") | (calendar.category.eq("M1000") & calendar.city.ne("Monte-Carlo"))
    assert calendar.category.eq("GS").sum() == 4
    assert (~mandatory).sum() <= 8  # 7, plus one for Paris, which rank 45 cannot enter
