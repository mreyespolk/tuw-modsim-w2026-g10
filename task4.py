"""Task 4: vary the model parameters and compare the winning species.

`sweep` runs the forest model from a random initial forest (as in Tasks 2/3) for every combination
of wind strength s and shade mortality β, `--runs` times each, in one pool of worker processes.
Per-year species counts of every run are saved, so the analysis can be redone without simulating
again (`load_sweep`, also used by task4.ipynb). From them it writes, for each report year: the win
probabilities per setting and species, the most likely winner per setting, and the changes of the
winner between neighbouring settings (candidate tipping points).

Output in --out-dir (default outputs/task4/sweep):
    settings.json              parameters of the sweep
    counts.csv.gz              s, β, seed, year and one count column per species (one row per run and year)
    win_probabilities.csv      year, s, β, species, wins, runs, probability, ci_low, ci_high
    most_likely_winners.csv    year, s, β, winner, probability
    winner_changes.csv         year and the columns of `metrics_tracker.winner_changes`

`boundary` (question c: seeds landing outside the grid are lost) runs the same model on square grids
of several sizes, for a few wind strengths at one β. The smaller the grid, the larger the share of
cells near the border, where seeds are lost and no shade comes from outside. It records the seeds
each species loses outside the grid and, at the report years, trees by distance to the edge.

Output in --out-dir (default outputs/task4/boundary):
    settings.json              parameters of the experiment
    counts.csv.gz              grid size, s, β, seed, year, one count column per species
    seed_loss.csv              grid size, s, run, seed, species, seeds produced and lost outside over all
                               years, share lost
    edge_counts.csv.gz         grid size, s, year, seed, distance to the edge (cells), cells, one count
                               column per species
    win_probabilities.csv      grid size, year, s, β, species, wins, runs, probability, ci_low, ci_high
    shares.csv                 grid size, s, year, species, mean and std of the species' share across runs
    edge_summary.csv           grid size, s, year, run, seed, species, edge/interior cover and share (--edge-band)

Examples (small and quick):
    python task4.py sweep --rows 30 --cols 30 --years 50 --runs 4 --wind-strengths 5 20 --shade-mortalities 0 1
    python task4.py boundary --grid-sizes 20 40 --wind-strengths 10 --years 30 --runs 4 --report-years 30 --edge-band 5
"""

import argparse
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from tree_propagation.consts import DEFAULT_RANDOM_SEED
from tree_propagation.environment import (
    DEFAULT_ESTABLISHMENT_PROBABILITY,
    DEFAULT_SHADE_MORTALITY,
    EnvironmentState,
)
from tree_propagation.forest import DEFAULT_CELL_SIZE
from tree_propagation.metrics_tracker import (
    MonteCarloMetricsTracker,
    RunMetricsTracker,
    most_likely_winners,
    sweep_win_table,
    winner_changes,
)
from tree_propagation.simulation import RandomForestFactory, run_monte_carlo_sweep
from tree_propagation.species_config import SpeciesConfig, load_species_configs_from_csv

# Same defaults as task2.py (not imported from there: it switches matplotlib to a file-only backend,
# which would break the plots of a notebook that imports this module).
DEFAULT_ROWS = 100
DEFAULT_COLS = 100
DEFAULT_INITIAL_COVERAGE_PCT = 7.5
SPECIES_CSV = Path("data/tree_species_config.csv")

DEFAULT_SWEEP_DIR = Path("outputs/task4/sweep")
DEFAULT_YEARS = 250
DEFAULT_RUNS = 16
DEFAULT_WIND_STRENGTHS = (2, 5, 10, 20, 30)
DEFAULT_SHADE_MORTALITIES = (0.0, 0.15, 0.3, 0.6, 1.0)
DEFAULT_REPORT_YEARS = (50, 250)

DEFAULT_BOUNDARY_DIR = Path("outputs/task4/boundary")
DEFAULT_GRID_SIZES = (25, 50, 100, 200)
DEFAULT_BOUNDARY_WIND_STRENGTHS = (10, 30)
DEFAULT_EDGE_BAND = 10  # cells (50 m): the edge zone of the edge/interior comparison

PARAMETERS = ("wind_strength", "shade_mortality")  # order of the values in a setting key (s, β)

SettingKey = tuple[int, float]


@dataclass(frozen=True)
class SweepConfig:
    """Parameters of a sweep; stored as settings.json next to the results."""

    wind_strengths: tuple[int, ...] = DEFAULT_WIND_STRENGTHS
    shade_mortalities: tuple[float, ...] = DEFAULT_SHADE_MORTALITIES
    runs: int = DEFAULT_RUNS
    seed: int = DEFAULT_RANDOM_SEED
    years: int = DEFAULT_YEARS
    rows: int = DEFAULT_ROWS
    cols: int = DEFAULT_COLS
    cell_size: float = DEFAULT_CELL_SIZE
    coverage_pct: float = DEFAULT_INITIAL_COVERAGE_PCT
    establishment_probability: float = DEFAULT_ESTABLISHMENT_PROBABILITY
    species: tuple[str, ...] = field(default_factory=tuple)  # filled in from the species CSV

    def __post_init__(self) -> None:
        if not self.wind_strengths or not self.shade_mortalities:
            raise ValueError("At least one wind strength and one shade mortality are required.")
        if self.runs < 1 or self.years < 1:
            raise ValueError("runs and years must be at least 1.")
        if self.rows < 1 or self.cols < 1:
            raise ValueError("rows and cols must be at least 1.")
        if not 0 <= self.coverage_pct <= 100:
            raise ValueError("coverage_pct must be between 0 and 100.")
        self.environments()  # validates s, β and p_est

    @property
    def capacity(self) -> int:
        return self.rows * self.cols

    @property
    def num_initial_trees(self) -> int:
        return min(self.capacity, round(self.coverage_pct / 100 * self.capacity))

    @property
    def seeds(self) -> range:
        return range(self.seed, self.seed + self.runs)

    def environments(self) -> dict[SettingKey, EnvironmentState]:
        """Environment of every setting, keyed by (s, β)."""
        return {
            (s, beta): EnvironmentState(
                wind_strength=s,
                shade_mortality=beta,
                establishment_probability=self.establishment_probability,
            )
            for s in self.wind_strengths
            for beta in self.shade_mortalities
        }


# ===== Running ===== #

def progress_printer(label: str = "") -> Callable[[int, int], None]:
    """Progress callback printing finished runs, elapsed time and an estimate of the time left."""

    start = time.perf_counter()

    def report(done: int, total: int) -> None:
        elapsed = time.perf_counter() - start
        remaining = elapsed / done * (total - done)
        print(f"\r  {label}{done}/{total} runs, {elapsed / 60:5.1f} min elapsed, ~{remaining / 60:5.1f} min left",
              end="" if done < total else "\n", flush=True)

    return report


def run_sweep(
    config: SweepConfig,
    species_configs: Mapping[str, SpeciesConfig],
    workers: int = 1,
    progress: bool = False,
    edge_years: Sequence[int] = (),
    label: str = "",
) -> dict[SettingKey, MonteCarloMetricsTracker]:
    """Simulate every setting of `config` with all its seeds (recording edge counts at `edge_years`)."""

    factory = RandomForestFactory(
        config.rows, config.cols, config.num_initial_trees, species_configs, config.cell_size,
    )
    return run_monte_carlo_sweep(
        factory,
        config.environments(),
        config.seeds,
        config.years,
        config.species,
        workers=workers,
        progress=progress_printer(label) if progress else None,
        edge_years=edge_years,
    )


# ===== Storing ===== #

def sweep_counts_frame(sweep: Mapping[SettingKey, MonteCarloMetricsTracker]) -> pd.DataFrame:
    """Wide table of a sweep: s, β, seed, year and one count column per species (one row per run and year)."""

    frames = []
    for (s, beta), monte_carlo in sweep.items():
        for seed, run in zip(monte_carlo.seeds, monte_carlo.runs, strict=True):
            frame = pd.DataFrame(run.species_counts, columns=list(run.species_names))
            frame.insert(0, "year", run.years)
            frame.insert(0, "seed", seed)
            frame.insert(0, "shade_mortality", beta)
            frame.insert(0, "wind_strength", s)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def save_sweep(
    sweep: Mapping[SettingKey, MonteCarloMetricsTracker],
    config: SweepConfig,
    out_dir: Path,
) -> None:
    """Write settings.json and counts.csv.gz to `out_dir`."""

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n")
    sweep_counts_frame(sweep).to_csv(out_dir / "counts.csv.gz", index=False)


def load_sweep(out_dir: Path) -> tuple[SweepConfig, dict[SettingKey, MonteCarloMetricsTracker]]:
    """Read a sweep written by `save_sweep` back into Monte Carlo trackers."""

    settings = json.loads((Path(out_dir) / "settings.json").read_text())
    config = SweepConfig(**{
        key: tuple(value) if isinstance(value, list) else value for key, value in settings.items()
    })
    counts = pd.read_csv(Path(out_dir) / "counts.csv.gz")
    species = list(config.species)

    sweep: dict[SettingKey, MonteCarloMetricsTracker] = {}
    for (s, beta), setting in counts.groupby(list(PARAMETERS), sort=False):
        monte_carlo = MonteCarloMetricsTracker(config.species, config.capacity)
        for seed, run in setting.groupby("seed", sort=False):
            run = run.sort_values("year")
            monte_carlo.add_run(
                RunMetricsTracker.from_counts(config.species, config.capacity, run["year"], run[species].to_numpy()),
                seed=int(seed),
            )
        sweep[(int(s), float(beta))] = monte_carlo
    return config, sweep


# ===== Analysis ===== #

def sweep_tables(
    sweep: Mapping[SettingKey, MonteCarloMetricsTracker],
    report_years: Sequence[int],
) -> dict[str, pd.DataFrame]:
    """Win probabilities, most likely winners and winner changes for each report year (column `year`)."""

    tables: dict[str, list[pd.DataFrame]] = {"win_probabilities": [], "most_likely_winners": [], "winner_changes": []}
    for year in report_years:
        wins = sweep_win_table(sweep, PARAMETERS, year)
        for name, table in (
            ("win_probabilities", wins),
            ("most_likely_winners", most_likely_winners(wins, PARAMETERS)),
            ("winner_changes", winner_changes(wins, PARAMETERS)),
        ):
            tables[name].append(table.assign(year=year).set_index("year").reset_index())
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}


def print_summary(tables: Mapping[str, pd.DataFrame]) -> None:
    winners = tables["most_likely_winners"]
    for year, table in winners.groupby("year"):
        grid = table.pivot(index="shade_mortality", columns="wind_strength", values="winner")
        print(f"\nMost likely winner after {year} years (rows: β, columns: s)")
        print(grid.to_string())

    changes = tables["winner_changes"]
    print(f"\nWinner changes between neighbouring settings: {len(changes)}, "
          f"of which significant: {int(changes['significant'].sum()) if len(changes) else 0}")
    if len(changes):
        print(changes.to_string(index=False))


# ===== Boundary experiment (question c) ===== #

@dataclass(frozen=True)
class BoundaryConfig:
    """Parameters of the boundary experiment; stored as settings.json next to the results."""

    grid_sizes: tuple[int, ...] = DEFAULT_GRID_SIZES  # cells per side of a square grid
    wind_strengths: tuple[int, ...] = DEFAULT_BOUNDARY_WIND_STRENGTHS
    shade_mortality: float = DEFAULT_SHADE_MORTALITY
    runs: int = DEFAULT_RUNS
    seed: int = DEFAULT_RANDOM_SEED
    years: int = DEFAULT_YEARS
    report_years: tuple[int, ...] = DEFAULT_REPORT_YEARS
    edge_band: int = DEFAULT_EDGE_BAND
    cell_size: float = DEFAULT_CELL_SIZE
    coverage_pct: float = DEFAULT_INITIAL_COVERAGE_PCT
    establishment_probability: float = DEFAULT_ESTABLISHMENT_PROBABILITY
    species: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.grid_sizes or not self.report_years:
            raise ValueError("At least one grid size and one report year are required.")
        if any(year < 0 or year > self.years for year in self.report_years):
            raise ValueError(f"report_years must lie between 0 and {self.years}.")
        max_band = (min(self.grid_sizes) - 1) // 2  # largest distance to the edge in the smallest grid
        if not 1 <= self.edge_band <= max_band:
            raise ValueError(f"edge_band must be between 1 and {max_band} cells for the smallest grid.")
        for size in self.grid_sizes:
            self.sweep_config(size)  # validates the remaining parameters

    def sweep_config(self, grid_size: int) -> SweepConfig:
        """The settings (s, β) on a `grid_size` × `grid_size` grid."""
        return SweepConfig(
            wind_strengths=self.wind_strengths,
            shade_mortalities=(self.shade_mortality,),
            runs=self.runs,
            seed=self.seed,
            years=self.years,
            rows=grid_size,
            cols=grid_size,
            cell_size=self.cell_size,
            coverage_pct=self.coverage_pct,
            establishment_probability=self.establishment_probability,
            species=self.species,
        )


BoundaryResults = dict[int, dict[SettingKey, MonteCarloMetricsTracker]]  # grid size → sweep


def run_boundary(
    config: BoundaryConfig,
    species_configs: Mapping[str, SpeciesConfig],
    workers: int = 1,
    progress: bool = False,
) -> BoundaryResults:
    """Run every wind strength on every grid size, recording edge counts at the report years."""

    return {
        size: run_sweep(
            config.sweep_config(size), species_configs, workers=workers, progress=progress,
            edge_years=config.report_years, label=f"{size}×{size}: ",
        )
        for size in config.grid_sizes
    }


def _with_grid_size(frame: pd.DataFrame, size: int) -> pd.DataFrame:
    frame = frame.copy()
    frame.insert(0, "grid_size", size)
    return frame


def boundary_tables(results: BoundaryResults, config: BoundaryConfig) -> dict[str, pd.DataFrame]:
    """All tables of the boundary experiment (see the module docstring), by file stem."""

    parts: dict[str, list[pd.DataFrame]] = {
        name: [] for name in ("counts", "seed_loss", "edge_counts", "win_probabilities", "shares", "edge_summary")
    }
    for size, sweep in results.items():
        parts["counts"].append(_with_grid_size(sweep_counts_frame(sweep), size))
        parts["win_probabilities"].append(
            _with_grid_size(sweep_tables(sweep, config.report_years)["win_probabilities"], size)
        )
        for (s, _), monte_carlo in sweep.items():
            setting = {"grid_size": size, "wind_strength": s}

            loss = monte_carlo.seed_loss_frame()
            parts["seed_loss"].append(pd.concat([pd.DataFrame(setting, index=loss.index), loss], axis=1))

            for year in config.report_years:
                at_year = {**setting, "year": year}

                shares = monte_carlo.at(year).groupby("species", sort=False)["share"].agg(["mean", "std"])
                shares = shares.rename(columns={"mean": "share_mean", "std": "share_std"}).reset_index()
                parts["shares"].append(pd.concat([pd.DataFrame(at_year, index=shares.index), shares], axis=1))

                edge = monte_carlo.edge_summary(year, config.edge_band)
                parts["edge_summary"].append(pd.concat([pd.DataFrame(at_year, index=edge.index), edge], axis=1))

                for seed, run in zip(monte_carlo.seeds, monte_carlo.runs, strict=True):
                    counts = run.edge_counts[year].reset_index()
                    columns = {**at_year, "seed": seed}
                    parts["edge_counts"].append(pd.concat([pd.DataFrame(columns, index=counts.index), counts], axis=1))

    return {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}


def save_boundary(results: BoundaryResults, config: BoundaryConfig, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Write settings.json and all tables to `out_dir`; returns the tables."""

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n")
    tables = boundary_tables(results, config)
    for name, table in tables.items():
        suffix = ".csv.gz" if name in ("counts", "edge_counts") else ".csv"
        table.to_csv(out_dir / f"{name}{suffix}", index=False)
    return tables


def load_boundary(out_dir: Path) -> tuple[BoundaryConfig, dict[str, pd.DataFrame]]:
    """Read the settings and tables written by `save_boundary`."""

    out_dir = Path(out_dir)
    settings = json.loads((out_dir / "settings.json").read_text())
    config = BoundaryConfig(**{
        key: tuple(value) if isinstance(value, list) else value for key, value in settings.items()
    })
    tables = {
        path.name.split(".")[0]: pd.read_csv(path)
        for path in sorted(out_dir.glob("*.csv*"))
    }
    return config, tables


def print_boundary_summary(tables: Mapping[str, pd.DataFrame], config: BoundaryConfig) -> None:
    wins = tables["win_probabilities"]
    best = wins.loc[wins.groupby(["grid_size", "wind_strength", "year"])["probability"].idxmax()]
    best = best.assign(winner=best["species"] + " " + (100 * best["probability"]).round().astype(int).astype(str) + "%")
    print("\nMost likely winner and its win probability (rows: grid size, columns: s and year)")
    print(best.pivot(index="grid_size", columns=["wind_strength", "year"], values="winner").to_string())

    loss = tables["seed_loss"].groupby(["wind_strength", "grid_size", "species"])
    loss = loss[["seeds_produced", "seeds_outside"]].sum()
    pooled = (loss["seeds_outside"] / loss["seeds_produced"]).unstack("grid_size")
    for s, table in pooled.groupby(level="wind_strength"):
        print(f"\nShare of seeds lost outside the grid, s = {s} (rows: species, columns: grid size)")
        print(table.droplevel("wind_strength").map("{:.1%}".format).to_string())

    edge = tables["edge_summary"]
    final = edge[edge["year"] == max(config.report_years)]
    difference = (final["edge_share"] - final["interior_share"]).groupby(
        [final["wind_strength"], final["species"], final["grid_size"]]
    ).mean().unstack("grid_size")
    for s, table in difference.groupby(level="wind_strength"):
        print(f"\nEdge share − interior share after {max(config.report_years)} years, mean over runs, s = {s} "
              f"(edge zone: outer {config.edge_band} cells)")
        print(table.droplevel("wind_strength").map("{:+.1%}".format).to_string())


# ===== CLI ===== #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sweep = commands.add_parser("sweep", help="simulate a grid of (s, β) settings and compare the winners")
    add = sweep.add_argument
    add("--wind-strengths", type=int, nargs="+", default=list(DEFAULT_WIND_STRENGTHS), help="values of s")
    add("--shade-mortalities", type=float, nargs="+", default=list(DEFAULT_SHADE_MORTALITIES), help="values of β")
    add("--runs", type=int, default=DEFAULT_RUNS, help="runs (seeds) per setting")
    add("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="first seed; runs use seed, seed+1, ...")
    add("--years", type=int, default=DEFAULT_YEARS)
    add("--rows", type=int, default=DEFAULT_ROWS)
    add("--cols", type=int, default=DEFAULT_COLS)
    add("--coverage", type=float, default=DEFAULT_INITIAL_COVERAGE_PCT, help="initial coverage in %%")
    add("--establishment-probability", type=float, default=DEFAULT_ESTABLISHMENT_PROBABILITY)
    add("--report-years", type=int, nargs="+", default=list(DEFAULT_REPORT_YEARS),
        help="years at which winners are compared (must be ≤ --years)")
    add("--workers", type=int, default=os.cpu_count() or 1, help="worker processes")
    add("--out-dir", type=Path, default=DEFAULT_SWEEP_DIR)

    boundary = commands.add_parser("boundary", help="compare grid sizes: effect of seeds lost outside the grid")
    add = boundary.add_argument
    add("--grid-sizes", type=int, nargs="+", default=list(DEFAULT_GRID_SIZES), help="cells per side")
    add("--wind-strengths", type=int, nargs="+", default=list(DEFAULT_BOUNDARY_WIND_STRENGTHS), help="values of s")
    add("--shade-mortality", type=float, default=DEFAULT_SHADE_MORTALITY, help="β")
    add("--runs", type=int, default=DEFAULT_RUNS, help="runs (seeds) per grid size and s")
    add("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="first seed; runs use seed, seed+1, ...")
    add("--years", type=int, default=DEFAULT_YEARS)
    add("--report-years", type=int, nargs="+", default=list(DEFAULT_REPORT_YEARS),
        help="years at which winners, shares and edge counts are recorded (≤ --years)")
    add("--edge-band", type=int, default=DEFAULT_EDGE_BAND, help="width of the edge zone in cells")
    add("--coverage", type=float, default=DEFAULT_INITIAL_COVERAGE_PCT, help="initial coverage in %%")
    add("--establishment-probability", type=float, default=DEFAULT_ESTABLISHMENT_PROBABILITY)
    add("--workers", type=int, default=os.cpu_count() or 1, help="worker processes")
    add("--out-dir", type=Path, default=DEFAULT_BOUNDARY_DIR)
    return parser.parse_args()


def main_boundary(args: argparse.Namespace, species_configs: Mapping[str, SpeciesConfig]) -> None:
    config = BoundaryConfig(
        grid_sizes=tuple(args.grid_sizes),
        wind_strengths=tuple(args.wind_strengths),
        shade_mortality=args.shade_mortality,
        runs=args.runs,
        seed=args.seed,
        years=args.years,
        report_years=tuple(args.report_years),
        edge_band=args.edge_band,
        coverage_pct=args.coverage,
        establishment_probability=args.establishment_probability,
        species=tuple(species_configs),
    )
    print(f"Boundary: grid sizes {list(config.grid_sizes)} × s {list(config.wind_strengths)} (β = "
          f"{config.shade_mortality}) × {config.runs} runs × {config.years} years, {args.workers} workers")
    results = run_boundary(config, species_configs, workers=args.workers, progress=True)
    tables = save_boundary(results, config, args.out_dir)
    print(f"Results written to {args.out_dir}/")
    print_boundary_summary(tables, config)


def main() -> None:
    args = parse_args()
    species_configs = load_species_configs_from_csv(SPECIES_CSV)
    if args.command == "boundary":
        main_boundary(args, species_configs)
    else:
        main_sweep(args, species_configs)


def main_sweep(args: argparse.Namespace, species_configs: Mapping[str, SpeciesConfig]) -> None:
    config = SweepConfig(
        wind_strengths=tuple(args.wind_strengths),
        shade_mortalities=tuple(args.shade_mortalities),
        runs=args.runs,
        seed=args.seed,
        years=args.years,
        rows=args.rows,
        cols=args.cols,
        coverage_pct=args.coverage,
        establishment_probability=args.establishment_probability,
        species=tuple(species_configs),
    )
    report_years = [year for year in args.report_years if year <= config.years]
    if not report_years:
        raise SystemExit(f"No report year is within the {config.years} simulated years.")
    if len(report_years) < len(args.report_years):
        print(f"Ignoring report years after the last simulated year {config.years}.")

    settings = len(config.wind_strengths) * len(config.shade_mortalities)
    print(f"Sweep: {settings} settings × {config.runs} runs × {config.years} years on a "
          f"{config.rows}×{config.cols} grid, {args.workers} workers")
    sweep = run_sweep(config, species_configs, workers=args.workers, progress=True)

    save_sweep(sweep, config, args.out_dir)
    tables = sweep_tables(sweep, report_years)
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
    print(f"Results written to {args.out_dir}/")

    print_summary(tables)


if __name__ == "__main__":
    main()
