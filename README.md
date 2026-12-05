# ATP Tour Route Optimization

Which tournaments should a professional tennis player enter in a season, given a limited travel budget?

This project plans the 2025 ATP season of a single player ranked 31–100. It picks the tournament route that maximizes **expected ranking points** while respecting the budget, the calendar, fatigue and the ATP ranking rules. It is a term project for an Optimization Theory and Applications course.

Planning uses only information from 2022–2024 plus the pre-season 2025 calendar and rules. 2025 results are used only to evaluate the plans.

## Model

The season is a directed acyclic graph: nodes are tournaments, and an arc `i → j` exists when `j` starts after `i` ends. A route is a path from the start of the season to its end. The problem is solved as a 0-1 integer linear program.

**Variables:** `x_i = 1` if tournament `i` is played, `y_ij = 1` if the player travels from `i` directly to `j`.

**Objective (two stages):**
1. maximize `Σ r_i x_i`, the expected ranking points;
2. among the plans with that value, minimize the total cost.

**Constraints:**
| Constraint | Meaning |
|---|---|
| Path flow | the chosen tournaments form one route, so no two overlap |
| Budget | travel on the arcs plus lodging at the tournaments is at most `B` |
| Required events | Grand Slams the player can enter directly are played |
| Fatigue | at most `L` weeks played in any `L + 1` consecutive weeks |
| Counting limit | at most `7 + n` "other" results; `n` is the number of mandatory events without direct entry (rulebook 9.03.B) |
| Entry | direct acceptance if the ranking reaches last season's cut-off, otherwise through qualifying |

**Expected points `r_i`:** average points earned in 2022–2024 by players of the same ranking band (31–60 or 61–100) at tournaments of the same group (category and draw size; 250s and 500s also split into strong and weak fields). Direct entry and the qualifying route are estimated separately, and the qualifying value is capped at the direct one.

### Assumptions

These are assumptions, not data. The sensitivity experiment varies them.

| Parameter | Value |
|---|---|
| Travel, per leg (player and coach) | 400 USD + 0.20 USD/km; 0 within the same city |
| Lodging | 2,000 USD per tournament week |
| Qualifying | Grand Slams: one extra week; other events: 2 extra nights |
| Maximum consecutive weeks `L` | 4 |
| Home city | Madrid (in the evaluation, the capital of the player's country) |

## Methods

| Method | Description |
|---|---|
| Exact MILP | [HiGHS](https://highs.dev/) solver, two-stage; also provides the LP relaxation and the budget shadow price |
| Greedy | repeatedly adds the feasible event with the most points per extra dollar |
| Simulated annealing | add, remove and swap moves over feasible plans, starting from the greedy plan |

Every plan is checked by an independent feasibility function (`Problem.violations`).

## Results

**Method comparison** (59 tournaments, 14 scenarios): the MILP solves every case to optimality with a median time of about 0.4 s. Greedy reaches the optimum in 5 of 14 (mean gap 3.9%, worst 16.8%). Simulated annealing reaches it in 129 of 140 runs (mean gap 0.32%, worst 5.0%).

**Scaling** (synthetic instances, 60–1000 tournaments): the MILP is optimal on every instance up to 500 tournaments (median 26 s). At 1000 it hits the 60 s limit on two of three instances, within 0.11% of the bound. Neither heuristic beat the MILP in any run.

![Solve time and optimality gap against instance size](reports/figures/scaling.png)

**Budget:** the curve below shows expected points against the budget, with Grand Slams required and with mandatory Masters 1000 events also required.

![Expected points against budget](reports/figures/budget_curve.png)

**Comparison with real 2025 schedules:** each model plan gets the same budget as the player's real route. Both are scored with 2025 group averages.

| Ranking band | Players with a model plan | Model scores higher | Median score, real / model |
|---|---|---|---|
| 31–60 | 30 of 30 | 23 | 908 / 929 |
| 61–100 | 37 of 40 | 6 | 548 / 503 |

Read this with care:
- For ranks 31–60 the result depends on the yardstick: without the field-strength split the model is higher for only 10 of 30.
- For ranks 61–100 the model is behind. Among the 24 players who played all four Grand Slams it beats none.
- The scores are group averages, not match outcomes. The comparison does not show what a player would have earned by following a plan.

## Running the project

Requires Python 3.9–3.13 (the pinned `numpy` does not support 3.14). Developed with Python 3.9 on macOS.

1. Install:
   ```sh
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
2. Download the raw data with the commands in [data/README.md](data/README.md). It is not part of this repository, and the next steps fail without it.
3. Reproduce the results (several minutes):
   ```sh
   make all
   ```
4. Run the tests:
   ```sh
   make test
   ```
5. Optional, the scaling experiment (about 35 minutes; times depend on the machine):
   ```sh
   make scaling
   ```

### What produces what

| Module (`python -m ...`) | Output |
|---|---|
| `src.data.tournaments` | `data/processed/tournaments.csv` |
| `src.features.expected_points` | `data/processed/expected_points.csv` |
| `src.optimization.solvers` | `reports/plans.csv` (method comparison), `reports/timings.csv` (local only) |
| `src.evaluation.season_2025` | `reports/evaluation_*.csv` |
| `src.evaluation.experiments` | `reports/exp_*.csv` (budget, LP relaxation, sensitivity, field strength, ranking) |
| `src.evaluation.scaling` | `reports/scaling.csv` |
| `src.visualization.figures` | `reports/figures/` |

## Repository layout

```
data/manual/      hand-typed 2025 calendar, point tables, city coordinates
data/processed/   tournament table and expected points
data/raw/         downloaded data (not committed)
src/data/         calendar and player selection
src/features/     expected points and entry cut-offs
src/optimization/ problem definition and solvers
src/evaluation/   2025 comparison and experiments
src/visualization/ figures
tests/            unit and cross-checks, including brute force against the MILP
reports/          result tables and figures
```

## Limitations

- Expected points are band averages; a player's form and surface skill are not modeled.
- The objective is deterministic, so extra tournaments as insurance against bad results have no value.
- The rule that lets a player replace up to three mandatory Masters 1000 results with better 250/500 results is not modeled.
- Travel and lodging costs are assumptions, and expected points are sensitive to the lodging price.
- Splitting 250s and 500s by field strength strongly affects which events are chosen.
- Injuries, wild cards for the player and personal preferences are ignored.
- The model is evaluated on one season.

## Related work and tools

- M. Meier, [*Optimizing a Professional Tennis Player's Tournament Schedule*](https://ulb-dok.uibk.ac.at/download/pdf/12259338.pdf), master's thesis, University of Innsbruck, 2025. It studies the same decision with a similar route formulation, a weighted travel-distance objective and winner's points. This project differs in the money budget, band-based expected points, entry and counting rules, and the players studied.
- Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method", *Mathematical Programming Computation*, 2018 (HiGHS).
- S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, "Optimization by simulated annealing", *Science*, 1983.
- Built with NumPy, pandas, Matplotlib and pytest.

## Attribution and license

Match and ranking data: [Jeff Sackmann / Tennis Abstract](https://github.com/JeffSackmann), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), taken from the archival mirror [Aneeshers/tennis-sackmann-archive](https://github.com/Aneeshers/tennis-sackmann-archive). The derived `data/processed/expected_points.csv` is shared under the same license.

The calendar, point tables and rules come from ATP Tour documents, which are not redistributed here. City coordinates were checked against the [Open-Meteo geocoding service](https://open-meteo.com/en/docs/geocoding-api), based on [GeoNames](https://www.geonames.org) (CC BY 4.0).

The whole project (code and results) is licensed under CC BY-NC-SA 4.0; see [LICENSE](LICENSE). Non-commercial use only.
