# Bees Algorithm: TSP and Continuous Optimisation (ACIT4610, Problem 1)

Implementation of the Bees Algorithm (BA) of Pham et al. (2006) for

- **Part A:** the symmetric Travelling Salesman Problem on six TSPLIB instances, with two neighbourhoods (swap and segment reversal);
- **Part B:** four continuous benchmark functions (Sphere, Rosenbrock, Rastrigin, Ackley) at dimensions 10 and 30.

Every run uses a budget of **30,000 objective evaluations** and every case is repeated with **10 seeds**: 120 TSP runs (6 instances x 2 neighbourhoods x 10 seeds) and 80 continuous runs (4 functions x 2 dimensions x 10 seeds).

## 1. Environment

- Machine: macOS, Apple silicon (arm64)
- Python 3.14.4
- numpy 2.5.4, pandas 3.1.1, matplotlib 3.11.2 (all pinned versions, including their dependencies, are in `requirements.txt`)

Setup (from the project folder, the one containing `src/` and `data/`):

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Project structure

```
.
├── README.md
├── requirements.txt
├── data/                     six original TSPLIB instances (.tsp)
├── src/
│   ├── tsp_loader.py         TSPLIB parsing + validation, rounded distances, tour length, tour validation
│   ├── functions.py          Sphere, Rosenbrock, Rastrigin, Ackley and their bounds
│   ├── ba_continuous.py      BA for real vectors (Part B) + evaluation counter
│   ├── ba_tsp.py             BA for permutations (Part A): swap and segment reversal
│   └── tests.py              checks of distances, tours, functions and data files
├── run_tsp.py                runs all Part A experiments (120 runs)
├── run_continuous.py         runs all Part B experiments (80 runs)
├── make_tables_plots.py      builds all tables and figures from the raw results
└── results/
    ├── tsp_runs.csv, tsp_histories.npz, tsp_settings.json
    ├── continuous_runs.csv, continuous_histories.npz, continuous_settings.json
    ├── tables/               summary and improvement tables (.csv and .md)
    └── figures/              convergence plots, route plot, boxplots (.png)
```

## 3. Data

The six TSPLIB instances were downloaded on **5 November 2026** from Heidelberg University as compressed files and decompressed into `data/`. They are unmodified.

Base URL: `https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/`

| Instance | Source file | Cities | Distance type | Optimal tour length |
|---|---|---|---|---|
| eil51 | `.../tsp/eil51.tsp.gz` | 51 | EUC_2D | 426 |
| berlin52 | `.../tsp/berlin52.tsp.gz` | 52 | EUC_2D | 7,542 |
| st70 | `.../tsp/st70.tsp.gz` | 70 | EUC_2D | 675 |
| eil76 | `.../tsp/eil76.tsp.gz` | 76 | EUC_2D | 538 |
| kroA100 | `.../tsp/kroA100.tsp.gz` | 100 | EUC_2D | 21,282 |
| ch150 | `.../tsp/ch150.tsp.gz` | 150 | EUC_2D | 6,528 |

(Full URL of each file = base URL + file name, for example `https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/berlin52.tsp.gz`.)

Optimal lengths come from the TSPLIB page of optimal solutions. They are used **only** to compute the percentage gap after a run, never to initialise or guide the search.

Distance rule (TSPLIB EUC_2D): `d_ij = floor( sqrt((a_i - a_j)^2 + (b_i - b_j)^2) + 0.5 )`, with every edge rounded before the tour length is summed, including the return edge.

`load_tsplib` validates NAME, TYPE (must be TSP), DIMENSION, EDGE_WEIGHT_TYPE (must be EUC_2D), the presence of NODE_COORD_SECTION, that the number of coordinate rows equals DIMENSION, and that the city identifiers are unique and equal 1..n.

## 4. BA settings

### Common to both parts

- Budget: 30,000 objective evaluations per run.
- Counted evaluations: the initial population, every recruited neighbour (including rejected ones), and every fresh scout.
- Stopping: at the budget; the last iteration may be incomplete.
- Recorded per run: seed, initial best value (best of the initial population), best-so-far value after every evaluation, final best solution, number of evaluations, runtime.
- Iteration: sort the population; the best `m` bees are the selected sites and the best `e` of them are elite sites; each elite site gets `nep` recruited neighbours and each other selected site gets `nsp`; every site keeps the best of itself and its neighbours; the remaining `n - m` bees are replaced by fresh random scouts.

### Part A (TSP), identical for both neighbourhoods

| Setting | Value |
|---|---|
| n (scouts / population) | 10 |
| m (selected sites) | 3 |
| e (elite sites) | 1 |
| nep (neighbours per elite site) | 20 |
| nsp (neighbours per other selected site) | 10 |
| Evaluations per iteration | 20 + 2 x 10 + 7 = 47 |
| Initial population | uniformly shuffled permutations, city 1 fixed first |
| Neighbour | one random move: swap two positions, or reverse the segment between two positions; positions drawn from 2..n so city 1 never moves |

These settings were chosen in a small pilot on randomly generated 52- and 150-city instances (four settings, three seeds each). They were **not** tuned on the TSPLIB instances or against the known optima.

### Part B (continuous)

| Setting | Value |
|---|---|
| n (scouts / population) | 30 |
| m (selected sites) | 10 |
| e (elite sites) | 3 |
| nep (neighbours per elite site) | 10 |
| nsp (neighbours per other selected site) | 5 |
| Evaluations per iteration | 3 x 10 + 7 x 5 + 20 = 85 |
| Initial population | uniform within the bounds |
| Neighbour | each coordinate changed independently by a uniform draw in [-10%, +10%] of (upper bound - lower bound), then clipped to the bounds |

These settings were chosen in advance and not tuned.

| Function | Bounds per coordinate | Global minimum |
|---|---|---|
| Sphere | [-5.12, 5.12] | f(0) = 0 |
| Rosenbrock | [-5, 10] | f(1) = 0 |
| Rastrigin | [-5.12, 5.12] | f(0) = 0 |
| Ackley | [-32.768, 32.768] | f(0) = 0 |

Dimensions: D = 10 and D = 30. Known minimisers are used only in `src/tests.py`, never in the search.

## 5. Seeds

The seed list is **1, 2, 3, 4, 5, 6, 7, 8, 9, 10** for every case, in both parts. Each run creates its own generator with `numpy.random.default_rng(seed)`. For a given instance and seed, the swap and reversal versions start from the same initial population.

## 6. How to run

Activate the environment first: `source .venv/bin/activate`.

**Checks** (distance rounding, tour validation, functions at the known minimiser and at a second point, all six data files):

```
python src/tests.py
```

**One run** (example: berlin52, segment reversal, seed 1; output goes to a separate folder so the full results are not overwritten):

```
python run_tsp.py --instances berlin52 --moves reverse --seeds 1 --out-dir results/single_run
python run_continuous.py --functions rastrigin --dims 10 --seeds 1 --out-dir results/single_run
```

**Full experiment set** (120 TSP runs and 80 continuous runs; under a minute on the machine above):

```
python run_tsp.py
python run_continuous.py
```

**Tables and figures** (reads the raw results in `results/`):

```
python make_tables_plots.py
```

Outputs:

- `results/tables/tsp_summary`, `tsp_improvement`, `continuous_summary`, `continuous_improvement` (`.csv` and `.md`)
- `results/figures/convergence_berlin52.png`, `convergence_ch150.png`, `route_berlin52.png`, `convergence_rastrigin_D10.png`, `boxplots_D30.png`

## 7. Raw results

- `tsp_runs.csv`: instance, cities, optimum, move, seed, initial best, final length, gap (%), runtime (s), evaluations, final tour (city identifiers 1..n, starting at 1).
- `continuous_runs.csv`: function, dimension, seed, initial best, final value, runtime (s), evaluations, final vector.
- `*_histories.npz`: best-so-far value after each of the 30,000 evaluations, one array per run (keys `instance__move__seed` and `function__dim__seed`).
- `*_settings.json`: BA settings, budget, seeds, Python and NumPy versions.

## 8. Notes

- Gap(%) = 100 x (L_BA - L*) / L*, where L* is the optimal length in the table above and L_BA is the final best valid tour length.
- The standard deviations in the tables are sample standard deviations (n - 1) over the 10 runs.
- Runtime is wall-clock time of the BA loop only (`time.perf_counter`), measured on the machine described in section 1.
- Every TSP run asserts that its final tour is a valid permutation starting at city 1 and that its recomputed length equals the recorded best value.