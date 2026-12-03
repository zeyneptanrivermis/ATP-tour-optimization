"""Exact MILP (HiGHS), a ratio greedy baseline (points per extra dollar) and simulated annealing.

Run: python3 -m src.optimization.solvers
"""
import math
import random
import time
from functools import partial

import highspy
import pandas as pd

from src.optimization.problem import ROOT, Problem, load_problem, travel_cost


def milp(p: Problem):
    """Best plan, or None when no plan exists (budget below the cost of the required events)."""
    ids = [i for i in range(len(p.events)) if p.events.eligible.iat[i]]
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("mip_rel_gap", 0.0)
    x = {i: h.addBinary() for i in ids}
    arcs = [("s", "e")] + [("s", i) for i in ids] + [(i, "e") for i in ids]
    arcs += [(i, j) for i in ids for j in ids if p.follows(i, j)]
    y = {a: h.addBinary() for a in arcs}

    def cost(i, j):
        if (i, j) == ("s", "e"):
            return 0.0
        return travel_cost(p.home if i == "s" else p.place(i), p.home if j == "e" else p.place(j))

    # one path from s to e that visits exactly the chosen events
    h.addConstr(sum(y[a] for a in arcs if a[0] == "s") == 1)
    h.addConstr(sum(y[a] for a in arcs if a[1] == "e") == 1)
    for k in ids:
        h.addConstr(sum(y[a] for a in arcs if a[1] == k) == x[k])
        h.addConstr(sum(y[a] for a in arcs if a[0] == k) == x[k])
    spent = sum(cost(*a) * y[a] for a in arcs) + sum(p.lodging(i) * x[i] for i in ids)
    h.addConstr(spent <= p.budget)
    for i in p.required:
        h.addConstr(x[i] == 1)
    # z[w] = 1 if week w is played; at most max_weeks of any max_weeks + 1 in a row
    z = {w: h.addVariable(lb=0, ub=1) for w in sorted({w for i in ids for w in p.played_weeks(i)})}
    # events sharing a blocked week exclude each other, so their sum bounds z (tighter LP relaxation)
    for w in z:
        blocking = [x[i] for i in ids if w in p.weeks(i)]
        if blocking:
            h.addConstr(z[w] >= sum(blocking))
        for i in ids:
            if w in p.played_weeks(i) and w not in p.weeks(i):
                h.addConstr(z[w] >= x[i])
    for t in z:
        window = [z[w] for w in range(t, t + p.max_weeks + 1) if w in z]
        if len(window) > p.max_weeks:
            h.addConstr(sum(window) <= p.max_weeks)
    others = [x[i] for i in ids if not p.events.mandatory.iat[i]]
    if others:
        h.addConstr(sum(others) <= p.other_slots)

    points = sum(float(p.events.points.iat[i]) * x[i] for i in ids)
    h.maximize(points)
    if h.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
        return None
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getModelStatus()
    # many events share the same expected points: among the best plans take the cheapest
    h.addConstr(points >= h.getObjectiveValue() - 1e-6)
    h.minimize(spent)
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getModelStatus()
    return p.route([i for i in ids if h.val(x[i]) > 0.5])


def greedy(p: Problem):
    """Repeatedly add the feasible event with the most points per extra dollar of route cost."""
    plan = p.required
    if p.violations(plan):
        return None
    while True:
        base = p.cost(plan)
        options = [i for i in range(len(p.events))
                   if i not in plan and p.events.points.iat[i] > 0 and not p.violations(plan + [i])]
        if not options:
            return p.route(plan)
        # a detour never costs less than lodging, so the denominator is positive
        plan.append(max(options, key=lambda i: p.events.points.iat[i] / (p.cost(plan + [i]) - base)))


def anneal(p: Problem, iters: int = 20_000, t0: float = 10.0, t1: float = 0.01, seed: int = 0):
    """Simulated annealing over feasible plans only, starting from the greedy plan, so never worse than greedy.

    Moves: add, remove or swap one optional event; infeasible neighbours are rejected.
    The walk sees points only; the best plan kept is the cheapest among the highest-scoring ones visited.
    """
    rng = random.Random(seed)
    start = greedy(p)
    if start is None:
        return None
    required = set(p.required)
    optional = [i for i in range(len(p.events)) if p.events.eligible.iat[i] and i not in required]
    rank = lambda s: (round(p.points(s), 6), -p.cost(s))  # round: float sums depend on order
    plan, cur = set(start), p.points(start)
    best, best_rank = set(plan), rank(plan)
    for k in range(iters):
        t = t0 * (t1 / t0) ** (k / iters)  # geometric cooling
        inside = [i for i in optional if i in plan]
        outside = [i for i in optional if i not in plan]
        r, new = rng.random(), set(plan)
        if inside and (r < 0.2 or not outside):
            new.remove(rng.choice(inside))
        elif inside and r < 0.6:
            new.remove(rng.choice(inside))
            new.add(rng.choice(outside))
        elif outside:
            new.add(rng.choice(outside))
        else:
            break  # nothing optional to move
        if p.violations(list(new)):
            continue
        s = p.points(new)
        if s >= cur or rng.random() < math.exp((s - cur) / t):
            plan, cur = new, s
            if (r_new := rank(plan)) > best_rank:
                best, best_rank = set(plan), r_new
    return p.route(list(best))


SA_SEEDS = range(10)  # one seed says little about a randomised method


if __name__ == "__main__":
    rows, timings = [], []
    for rank in (45, 80):  # middle of the two ranking bands
        for require_masters, budgets in ((False, (45_000, 60_000, 75_000, 90_000)), (True, (70_000, 80_000, 90_000))):
            for budget in budgets:
                p = load_problem(rank, budget, require_masters=require_masters)
                runs = [("milp", None, milp), ("greedy", None, greedy)]
                runs += [("anneal", s, partial(anneal, seed=s)) for s in SA_SEEDS]
                for name, seed, solve in runs:
                    start = time.perf_counter()
                    plan = solve(p)
                    row = {"rank": rank, "required": "slams+masters" if require_masters else "slams",
                           "budget": budget, "method": name, "seed": seed,
                           "feasible": plan is not None}
                    # times change on every run, so they go to their own file and plans.csv stays stable
                    timings.append(row | {"seconds": round(time.perf_counter() - start, 3)})
                    if plan is not None:
                        assert not p.violations(plan), p.violations(plan)
                        row |= {"points": round(p.points(plan), 1), "events": len(plan), "cost": round(p.cost(plan)),
                                "route": "; ".join(p.events.key.iat[i] for i in plan)}
                    rows.append(row)
        for require_masters in (True, False):
            p = load_problem(rank, float("inf"), require_masters=require_masters)
            print(f"rank {rank}, required events only (masters={require_masters}): {p.cost(p.required):.0f} USD")
    out = pd.DataFrame(rows).astype({"seed": "Int64"})
    out.to_csv(ROOT / "reports/plans.csv", index=False)
    pd.DataFrame(timings).astype({"seed": "Int64"}).to_csv(ROOT / "reports/timings.csv", index=False)
    # gap to the optimum in percent, over all feasible scenarios (and all seeds for annealing)
    scenario = ["rank", "required", "budget"]
    best = out[out.method == "milp"].set_index(scenario).points.rename("optimum")
    g = out[out.feasible].join(best, on=scenario)
    g["gap"] = 100 * (1 - g.points / g.optimum)
    # split by scenario type: annealing solves every slams+masters case, which would flatter the pooled figure
    print(g.groupby(["required", "method"]).gap.agg(runs="size", optimal=lambda x: (x < 1e-9).sum(), mean="mean",
                                      median="median", worst="max").round(3).to_string())
    sa = g[g.method == "anneal"].groupby(scenario).gap.agg(
        optimal=lambda x: (x < 1e-9).sum(), mean="mean", median="median", worst="max")
    print(sa.round(2).to_string())
    print(pd.DataFrame(timings).groupby("method").seconds.describe()[["min", "50%", "max"]].to_string())
    print("-> reports/plans.csv, reports/timings.csv")
