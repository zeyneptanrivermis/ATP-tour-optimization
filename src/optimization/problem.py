"""The tournament-route problem: data, route cost and an independent feasibility check.

A plan is just a set of tournament indices: events cannot overlap, so the route is their date order.
"""
from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# ASSUMPTIONS, not data (player plus coach, USD). Varied in the sensitivity experiments.
TRAVEL_FIXED = 400.0
TRAVEL_PER_KM = 0.20
LODGING_PER_WEEK = 2000.0
MAX_CONSECUTIVE_WEEKS = 4
HOME = (40.42, -3.70)  # Madrid
BASE_SLOTS = 7  # rulebook 9.03.B


def travel_cost(a, b) -> float:
    (la1, lo1), (la2, lo2) = [(radians(x), radians(y)) for x, y in (a, b)]
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    if tuple(a) == tuple(b):
        return 0.0  # same city; a distance threshold would break the triangle inequality
    return TRAVEL_FIXED + TRAVEL_PER_KM * 2 * 6371 * asin(sqrt(min(1.0, h)))


@dataclass
class Problem:
    events: pd.DataFrame  # key, points, start_week, n_weeks, duration_weeks, lat, lon, mandatory, slam, eligible
    budget: float
    home: tuple = HOME
    max_weeks: int = MAX_CONSECUTIVE_WEEKS
    require_masters: bool = False  # True: mandatory Masters are required too (experiment scenario)

    @property
    def other_slots(self) -> int:
        """Countable non-mandatory results: 7, plus one per mandatory event the player cannot enter."""
        return BASE_SLOTS + int((self.events.mandatory.to_numpy() & ~self.events.eligible.to_numpy()).sum())

    def place(self, i):
        return (self.events.lat.iat[i], self.events.lon.iat[i])

    def lodging(self, i) -> float:
        return LODGING_PER_WEEK * self.events.duration_weeks.iat[i]

    def calendar(self):
        """The one place the week rules live: start, end (exclusive) and first played week, per event.

        Cincinnati blocks one week but is played over two, so its first played week is before its start.
        """
        start = self.events.start_week.to_numpy()
        end = start + self.events.n_weeks.to_numpy()
        return start, end, end - self.events.duration_weeks.to_numpy()

    def follows(self, i, j) -> bool:
        start, end, _ = self.calendar()
        return start[j] >= end[i]

    def weeks(self, i) -> range:
        start, end, _ = self.calendar()
        return range(int(start[i]), int(end[i]))

    def played_weeks(self, i) -> range:
        """Weeks that count for fatigue."""
        _, end, first = self.calendar()
        return range(int(first[i]), int(end[i]))

    # Hot paths below read columns as numpy arrays: pandas .iat per element made annealing 10x slower.
    def route(self, plan) -> list:
        start = self.events.start_week.to_numpy()
        return sorted(plan, key=lambda i: start[i])

    def cost(self, plan) -> float:
        if not plan:
            return 0.0
        lat, lon = self.events.lat.to_numpy(), self.events.lon.to_numpy()
        stops = [self.home] + [(lat[i], lon[i]) for i in self.route(plan)] + [self.home]
        lodging = LODGING_PER_WEEK * self.events.duration_weeks.to_numpy()[list(plan)].sum()
        return sum(map(travel_cost, stops, stops[1:])) + float(lodging)

    def points(self, plan) -> float:
        return float(self.events.points.to_numpy()[list(plan)].sum())

    @property
    def required(self) -> list:
        """ASSUMPTION for realism: a player plays every Grand Slam they can enter.

        The rulebook only says the result counts; skipping is allowed and scores zero.
        """
        flag = self.events.mandatory if self.require_masters else self.events.slam
        return [int(i) for i in np.flatnonzero(flag.to_numpy() & self.events.eligible.to_numpy())]

    def violations(self, plan) -> list:
        route, bad = self.route(plan), []
        e = self.events
        start, end, first = self.calendar()
        if not e.eligible.to_numpy()[list(plan)].all():
            bad.append("entry")
        if not set(self.required) <= set(plan):
            bad.append("required")
        if any(start[j] < end[i] for i, j in zip(route, route[1:])):  # not follows(i, j)
            bad.append("overlap")
        if self.cost(plan) > self.budget + 1e-6:
            bad.append("budget")
        played = {w for i in plan for w in range(first[i], end[i])}  # played_weeks(i)
        if any(all(w + k in played for k in range(self.max_weeks + 1)) for w in played):
            bad.append("fatigue")
        if (~e.mandatory.to_numpy()[list(plan)]).sum() > self.other_slots:
            bad.append("counting")
        return bad


def load_problem(rank: int, budget: float, **kwargs) -> Problem:
    """The 2025 instance for a player with this season-start ranking (31-100)."""
    band = "31-60" if 31 <= rank <= 60 else "61-100" if 61 <= rank <= 100 else None
    assert band, "expected points exist only for ranks 31-100"
    t = pd.read_csv(ROOT / "data/processed/tournaments.csv")
    r = pd.read_csv(ROOT / "data/processed/expected_points.csv")
    r = r[r.band == band][["key", "expected_points", "cutoff_rank"]]
    e = t.merge(r, on="key", validate="1:1").rename(columns={"expected_points": "points"})
    assert len(e) == len(t), "expected_points.csv is stale: run make all"  # the merge would drop events silently
    e["slam"] = e.category.eq("GS")
    e["eligible"] = e.cutoff_rank.isna() | (rank <= e.cutoff_rank)
    return Problem(e, budget, **kwargs)
