from src.evaluation.scaling import instance
from src.optimization.solvers import milp


def test_instance_has_three_to_five_events_per_week():
    p = instance(60, 0)
    per_week = p.events.start_week.value_counts().sort_index()
    assert len(p.events) == 60 and per_week.iloc[:-1].between(3, 5).all()
    assert p.other_slots == 11  # 7 * 60 / 59, plus 4


def test_milp_reports_a_time_limit_instead_of_failing():
    p, info = instance(200, 0), {}
    plan = milp(p, time_limit=0.0, info=info)
    assert info["points_status"] == "Time limit reached"
    assert plan is None or not p.violations(plan)
    full = {}
    plan = milp(p, time_limit=60, info=full)
    assert full["points_status"] == "Optimal" and p.points(plan) <= full["bound"] + 1e-6
