# Modeling and Simulation W2026: Tree Propagation in Wien

- **Course**: Modeling and Simulation
- **Semester**: W2026
- **Group**: 10
- **Project**: Tree Propagation in Wien

## Project overview

An agent-based model of how tree species spread across Vienna. Each tree is an agent that grows,
matures, produces and disperses seeds, and eventually dies. Seeds can establish new trees on a
grid, where they compete for space and light. Starting from the real Vienna tree inventory, the
model simulates how the species composition of the city's trees develops over time.

The full assignment is in [docs/tree_propagation.pdf](./docs/tree_propagation.pdf).

### Limitations

The project will not handle city interference in the dispersal of seeds and establishment of trees,
as it would require obtaining a fine-grained exclusion map, and height map of man-made constructions.

## Project planning

Project plan including responsibilities, status and dependencies:<br>
<https://docs.google.com/spreadsheets/d/1kVtIJiJGVDGRkX_ikg5S-Yd9biN36jSuWd2YMtzkjLM/edit?gid=0#gid=0>

### Current status

Progress against the assignment tasks ([docs/tree_propagation.pdf](./docs/tree_propagation.pdf)):

## Agent model

Each tree is an agent with a species σ, an age a in years, a height class k and an exact position
(x, y) in meters. One time step is one year. Within a year, seed production and dispersal,
establishment, growth and mortality run in this order. Seeds are produced and dispersed from the state
at the beginning of the year; within each step, all trees and seeds are updated simultaneously. Symbols are listed in [Species parameters](#species-parameters).

1. **Height class.** A tree climbs one class every T years up to its species' maximum K:
   `k = min(⌊a / T⌋, K)`. If only the height class is known (e.g. from the tree register), the age
   is set to `a = k · T`.
2. **Seed production.** A tree is mature if `a ≥ A`. A mature tree with `k ≥ 1` produces
   `N ~ Poisson(φ · k)` seeds.
3. **Seed dispersal.** Every seed travels a distance `r ~ Exp` with mean r̄ from the parent's exact
   position:
   - *Wind:* `r̄ = s · f · k` (s = wind strength). The direction is drawn from the wind rose: pick
     one of 8 sectors by its frequency, draw an angle uniformly within the 45° sector, then turn it
     180°. The wind rose gives where the wind blows *from*; seeds fly downwind.
   - *Animal / gravity:* `r̄ = d` (fixed per species) and the direction is uniform.
4. **Establishment.** A seed landing outside the grid or on an occupied cell is lost. On an empty
   cell it establishes with probability `p_est · (1 − (1 − τ) · S)`. If several seeds establish in
   one cell, one is chosen uniformly at random.
5. **Growth.** Every tree, including this year's newborns, ages by one year and its height class is
   updated.
6. **Mortality.** A tree dies with probability `min(1, 1 / L + β · (1 − τ) · S)`, using the shade
   after growth. Deaths take effect together, so a tree dying this year still shades its neighbours.

**Shade S** is the fraction of the 8 neighbouring cells holding a tree taller than the one in the
cell (height 0 for an empty cell). Cells outside the grid count as empty; the denominator is always 8.

Global defaults from the assignment: Δ = 5 m, s = 10, p_est = 0.5, β = 0.3.

### Spatial model conventions

The assignment defines the model on a grid of square cells (edge length Δ, default 5 m). Tree
agents keep exact positions; grid cells are derived from them:

- **Coordinates:** positions `(x, y)` are real-valued **meters** (`+x` = East, `+y` = North).
  Meters are the single spatial unit for positions, dispersal distances, cell size and plots.
- **Dispersal origin:** seeds are dispersed from the parent tree's **exact** `(x, y)`.
- **Seedling placement:** a tree established from a seed is created at the **exact** landing
  location.
- **Grid:** grid rules (one tree per cell, shade, seeds outside the grid are lost) use the cell
  *derived* from an exact position.
- **Bearings** are measured in degrees clockwise from North.

## Data

### Species parameters

[data/tree_species_config.csv](./data/tree_species_config.csv) holds one row per species and is the
single source of truth for the trait values (they may deviate from Table 1 of the assignment, _as modified by raising issues with the initial table with the project supervisor_). It is loaded and validated by `load_species_configs_from_csv()` in
[species_config.py](./src/tree_propagation/species_config.py). The column-to-field mapping below is
defined once in `CSV_COLUMNS` there; keep this table in sync when changing it.

| CSV column  | Symbol | `SpeciesConfig` field        | Meaning                                                   |
|-------------|--------|---------------------------|-----------------------------------------------------------|
| `species`   | σ      | `species_name`            | Species name (German), unique key                         |
| `dispersal` | –      | `dispersal_type`          | `wind`, `animal` or `gravity`                             |
| `f`         | f      | `wind_spreading_factor`   | Spreading factor; required for `wind`, empty otherwise    |
| `d_m`       | d      | `mean_dispersal_distance` | Mean dispersal distance [m]; required for `animal`/`gravity`, empty otherwise |
| `phi`       | φ      | `fecundity`               | Fecundity factor (seeds per year per height class)        |
| `A_yr`      | A      | `maturity_age`            | Age at maturity [yr]                                      |
| `T_yr`      | T      | `years_per_height_class`  | Years per height class [yr]                               |
| `K`         | K      | `maximal_height_class`    | Maximal height class                                      |
| `L_yr`      | L      | `mean_life_span`          | Mean life span [yr]; must exceed A                        |
| `tau`       | τ      | `shade_tolerance`         | Shade tolerance in [0, 1]                                 |

### Vienna tree register

[data/trees_vienna.csv](./data/trees_vienna.csv) is the preprocessed Vienna tree register
(*Baumkataster*) provided with the assignment for Task 5. Each row is one tree:

| Column         | Meaning                                                          |
|----------------|------------------------------------------------------------------|
| `district`     | Vienna district number (1–23)                                    |
| `x_m`, `y_m`   | Position in meters east and north of a fixed reference point     |
| `species`      | One of the species in the species parameter CSV                 |
| `height_class` | Height class k                |

## Quickstart

Requires **Python ≥ 3.11**.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"   # [dev]: pytest, ruff, jupyter

pytest                    # run the test suite
streamlit run app.py      # launch the dashboard locally
```

## Forest simulation script

[task2.py](./task2.py) runs the forest simulation from a random initial forest, prints run times and
the final composition, and saves a GIF of the first run. Run it from the repository root:

```sh
python task2.py                                  # defaults: 100×100 cells, 250 years, 7.5% coverage
python task2.py --seed 42 --year-step 5          # other seed, one frame every 5 years
python task2.py --runs 10 --no-gif               # time 10 runs (seeds 10–19) without a GIF
python task2.py --style scatter --rows 30 --cols 30
```

- **`--style`**: `heatmap` (default) fills each cell with its species' color, lighter for shorter
  trees, and stays readable on large grids. `scatter` draws one marker per tree, best on small grids.
- **Species composition**: a panel next to the map shows each species' share of all trees over time;
  `--no-shares` hides it.
- **Initial forest**: set by `--coverage` (percent of cells) or `--trees` (count).
- **Output**: `outputs/`, with a filename built from the parameters, e.g.
  `task2_heatmap_100x100_250y_750trees_seed10_step1_10fps.gif`. Use `--out` for another path.

Wind strength, p_est and β always use the global defaults. `python task2.py --help` lists all options.

## Task 4: parameter variation

[task4.py](./task4.py) runs the Monte Carlo experiments of Task 4 in parallel worker processes and saves
the results, so that [task4.ipynb](./task4.ipynb) can analyse them without simulating again. Run it from
the repository root:

```sh
python task4.py sweep       # s ∈ {2,5,10,20,30} × β ∈ {0,0.15,0.3,0.6,1}, 16 runs each, 100×100 cells, 250 years (~40 min)
python task4.py boundary    # grids of 25–200 cells per side at s = 10 and 30, for seeds lost at the edge (~15 min)
python task4.py sweep --rows 30 --cols 30 --years 50 --runs 4 --wind-strengths 5 20 --shade-mortalities 0 1  # quick test
```

- **`sweep`**: every combination of `--wind-strengths` and `--shade-mortalities`, `--runs` times each. Saves
  the species counts of every run and year, and for each of `--report-years` the win probabilities, the
  most likely winner per setting and the winner changes between neighbouring settings.
- **`boundary`**: the same model on square grids of `--grid-sizes` cells per side. Also records the seeds
  each species loses outside the grid and the trees by distance to the grid edge.
- **Output**: `outputs/task4/sweep/` or `outputs/task4/boundary/`; `--out-dir` sets another folder. The
  notebook loads `sweep`, `refine_year50`, `refine_year250` and `boundary`; the commands for the two
  refinements are in its introduction. These results are committed, so the notebook runs in seconds instead
  of after about 1 h 40 min of simulation (times on 16 cores).
- **Workers**: `--workers` (default: all CPU cores). The results do not depend on the number of workers.

`python task4.py sweep --help` and `python task4.py boundary --help` list all options.

## Interactive dashboard

The interactive dashboard was created using Streamlit.

### Public dashboard

The public dashboard is hosted on Streamlit Community Cloud and reflects the state of the Streamlit
app on the `dev` branch.<br>
https://tuw-modsim-w2026-g10-f7w2jy8hjot5v3kxiwrp7o.streamlit.app/

### Running the dashboard locally

To test modifications locally before they reach the public dashboard, run:

```sh
streamlit run app.py
```

### App overview

**Sidebar (global parameters):** random seed (with a *New seed* button), wind strength s, number of
Monte Carlo instances N, and whether the plot axes are shared across the comparison columns. Seed and
wind strength also apply to the forest simulation; the other two only to the seed shadow tab.

- **Seed Shadow Simulation** – Compares three species side by side (by default one per dispersal
  type), each with its own height class k. Every column shows the summary metrics (total seeds,
  theoretical r̄, simulated mean distance, KS-test p-value), the 2D seed shadow, the distance
  distribution against the Exp(r̄) density, directional transects along the compass axes, and the
  species traits.
- **Wind Rose** – Polar plot and table of the wind rose sector probabilities (direction the wind
  blows *from*).
- **Species Overview** – Compares the traits of all species at a chosen reference height class:
  pioneer–climax trade-off, life-cycle timelines, dispersal reach and height class over age, a trait
  heatmap, a 3D trait-space explorer and the full parameter table.
- **Forest Simulation** – Runs the full yearly model on a random forest with a chosen grid, cell size,
  initial population, number of years, p_est and β. Shows summary metrics, an animated map of the
  trees and the population per species over time. The animation can skip years and draw trees at a
  fixed size; taller trees are drawn on top. Changing these display options does not rerun the
  simulation.

## Repository layout

```text
app.py                  Streamlit app
data/                   Species parameters and the Vienna tree inventory
docs/                   Assignment PDF and LaTeX report
src/tree_propagation/   Model package (agents, forest grid, dispersal, simulation, metrics, plots)
tests/                  pytest suite
task1.ipynb             Task 1: seed shadows per species; exports report figures and tables
task2.py                Task 2: forest simulation and GIF
task3.ipynb             Task 3: measures of the outcomes of the model
task4.py                Task 4: parameter sweeps and boundary experiment (saves results)
task4.ipynb             Task 4: analysis of the saved results
outputs/                Generated GIFs (not meant for version control) and Task 4 results (outputs/task4/)
```

## Git workflow

- **`main`** – Stable state; updated from `dev` at milestones (e.g. a finished task).
- **`dev`** – Integration branch. The public Streamlit dashboard is deployed from it.
- **`dev-<initials>`** – Personal working branches (e.g. `dev-MRP`), created from `dev`.

Typical cycle:

1. Update your branch from `dev` before starting new work.
2. Keep commits small and focused; prefix messages with the area they touch
   (e.g. `tree agent: …`, `viz: …`, `task 1: …`).
3. Run `ruff check .` and `pytest` before pushing.
4. Open a pull request into `dev` and have it reviewed by another group member.
5. Check the public dashboard after the merge.

## Linting

```sh
ruff check .
```

## Testing

```sh
pytest
```

## Development notes

<details>
<summary>Taking full-page screenshots of the Streamlit app (Firefox)</summary>

1. Open the dev tools: `CTRL + SHIFT + I`
2. Open the console and run this to let Streamlit's containers overflow:
    ```javascript
    document.querySelectorAll('#js-plotly-tester').forEach(el => el.remove());
    let el = document.querySelector('[data-testid="stMainBlockContainer"]');
    while (el && el.style) {
    el.style.overflow = 'visible';
    el.style.overflowY = 'visible';
    el.style.height = 'auto';
    el.style.maxHeight = 'none';
    el.style.position = 'relative';
    el.style.inset = 'auto';
    el = el.parentElement;
    }
    ```
3. Click back on the page, open the Firefox screenshot tool (`CTRL + SHIFT + S`) and choose
   full page.

</details>
