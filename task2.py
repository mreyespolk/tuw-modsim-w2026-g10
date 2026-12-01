import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # headless: render straight to file

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

from tree_propagation.consts import DEFAULT_RANDOM_SEED
from tree_propagation.environment import DEFAULT_ENVIRONMENT_STATE
from tree_propagation.forest import DEFAULT_CELL_SIZE, ForestGrid
from tree_propagation.models import ForestSnapshot
from tree_propagation.simulation import (
    DEFAULT_FOREST_SIMULATION_YEARS,
    ForestSimulation,
    ForestSimulationParams,
)
from tree_propagation.species_config import SpeciesConfig, load_species_configs_from_csv
from tree_propagation.visualization.matplot import animate_forest, animate_forest_heatmap, animate_forest_three_part

SPECIES_CSV = Path("data/tree_species_config.csv")
DEFAULT_OUTPUT_DIR = Path("outputs")

DEFAULT_ROWS = 100
DEFAULT_COLS = 100
# Initial share of occupied cells, in percent
DEFAULT_INITIAL_COVERAGE_PCT = 7.5


@dataclass
class Task2RunParams:
    seed: int = DEFAULT_RANDOM_SEED
    runs: int = 1
    years: int = DEFAULT_FOREST_SIMULATION_YEARS
    rows: int = 100
    cols: int = 100
    coverage: float = 7.5
    trees: int | None = None
    year_step: int = 1
    fps: int = 10
    style: Literal["quadrants", "heatmap", "scatter"] = "quadrants"
    no_height_shading: bool = False
    no_shares: bool = False
    fixed_size: bool = False
    out: Path | None = None
    no_gif: bool = False

    def __post_init__(self) -> None:
        capacity = self.rows * self.cols
        if self.trees is None:
            self.trees = min(capacity, round(self.coverage / 100 * capacity))
        if self.out is None:
            self.out = self._default_output_path()

    def _default_output_path(self) -> Path:
        parts = [
            "task2",
            self.style,
            f"{self.rows}x{self.cols}",
            f"{self.years}y",
            f"{self.trees}trees",
            f"seed{self.seed}",
            f"step{self.year_step}",
            f"{self.fps}fps",
        ]
        if self.style in ("heatmap", "quadrants") and self.no_height_shading:
            parts.append("noshade")
        if self.style == "scatter" and self.fixed_size:
            parts.append("fixedsize")
        if self.no_shares:
            parts.append("noshares")
        return DEFAULT_OUTPUT_DIR / f"{'_'.join(parts)}.gif"

    @property
    def capacity(self) -> int:
        return self.rows * self.cols


def initial_tree_count(coverage_pct: float, capacity: int) -> int:
    """Number of initial trees for a coverage percentage of a grid with `capacity` cells."""
    return min(capacity, round(coverage_pct / 100 * capacity))


def default_output_path(args: argparse.Namespace) -> Path:
    """GIF path named after the parameters that produced it."""
    parts = [
        "task2",
        args.style,
        f"{args.rows}x{args.cols}",
        f"{args.years}y",
        f"{args.trees}trees",
        f"seed{args.seed}",
        f"step{args.year_step}",
        f"{args.fps}fps",
    ]
    if args.style in ("heatmap", "quadrants") and args.no_height_shading:
        parts.append("noshade")
    if args.style == "scatter" and args.fixed_size:
        parts.append("fixedsize")
    if args.no_shares:
        parts.append("noshares")
    return DEFAULT_OUTPUT_DIR / f"{'_'.join(parts)}.gif"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="random seed of the first run (default: %(default)s)")
    add("--runs", type=int, default=1, help="number of simulations, seeds seed..seed+runs-1 (default: %(default)s)")
    add("--years", type=int, default=DEFAULT_FOREST_SIMULATION_YEARS, help="years to simulate (default: %(default)s)")
    add("--rows", type=int, default=DEFAULT_ROWS, help="grid rows (default: %(default)s)")
    add("--cols", type=int, default=DEFAULT_COLS, help="grid columns (default: %(default)s)")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument(
        "--coverage", type=float, default=DEFAULT_INITIAL_COVERAGE_PCT,
        help="initial coverage in percent of cells; trees = round(coverage/100 · rows · cols) (default: %(default)s)",
    )
    initial.add_argument("--trees", type=int, default=None, help="initial number of trees (overrides --coverage)")
    add("--year-step", type=int, default=1, help="show every N-th year in the GIF (default: %(default)s)")
    add("--fps", type=int, default=10, help="GIF frames per second (default: %(default)s)")
    add(
        "--style",
        choices=("quadrants", "heatmap", "scatter"),
        default="quadrants",
        help="quadrants: 3-part layout (heatmap + general + 3x3 grid); heatmap; scatter (default: %(default)s)",
    )
    add("--no-height-shading", action="store_true", help="heatmap: full species colour regardless of height")
    add("--no-shares", action="store_true", help="omit the species-composition panel next to the map")
    add("--fixed-size", action="store_true", help="scatter: same marker size for all trees instead of sizing by height")
    add("--out", type=Path, default=None,
        help=f"output GIF path (default: {DEFAULT_OUTPUT_DIR}/ with a name built from the parameters)")
    add("--no-gif", action="store_true", help="skip rendering the GIF (e.g. for timing only)")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.rows < 1 or args.cols < 1:
        parser.error("--rows and --cols must be at least 1")

    capacity = args.rows * args.cols
    if args.trees is None:
        if not 0 <= args.coverage <= 100:
            parser.error("--coverage must be between 0 and 100")
        args.trees = initial_tree_count(args.coverage, capacity)
    elif not 0 <= args.trees <= capacity:
        parser.error(f"--trees must be between 0 and the grid capacity ({capacity})")

    if args.out is None:
        args.out = default_output_path(args)
    return args


def run_simulation(
    run_params: Task2RunParams, species_configs: dict[str, SpeciesConfig], seed: int
) -> tuple[tuple[ForestSnapshot, ...], float]:
    """Run one simulation from a fresh random forest; return its history and the run time in seconds."""
    rng = np.random.default_rng(seed)
    forest = ForestGrid.random(
        rows=run_params.rows,
        cols=run_params.cols,
        num_trees=run_params.trees, # type: ignore
        configs=species_configs,
        rng=rng,
        cell_size=DEFAULT_CELL_SIZE,
    )
    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(
            environment_state=DEFAULT_ENVIRONMENT_STATE,
            num_years=run_params.years,
            seed=seed,
        ),
        rng=rng,
    )

    start = time.perf_counter()
    history = simulation.run()
    return history, time.perf_counter() - start


def run_seed(run_params: Task2RunParams, species_configs: dict[str, SpeciesConfig], seed: int, run_idx: int) -> tuple:
    history, elapsed = run_simulation(run_params, species_configs, seed)
    final = history[-1]
    top_species, top_count = max(final.species_counts.items(), key=lambda item: item[1], default=("—", 0))
    print(f"  run {run_idx:>2}/{run_params.runs}  seed {seed:>4}  {elapsed:6.2f} s  "
            f"final population {final.population:>5}  (top: {top_species} {top_count})")
    return history, elapsed


def print_final_composition(history: tuple[ForestSnapshot, ...], capacity: int) -> None:
    initial, final = history[0], history[-1]
    print(f"  population: {initial.population} → {final.population} "
          f"({100 * final.population / capacity:.0f}% occupancy)")
    for species, count in sorted(final.species_counts.items(), key=lambda item: -item[1]):
        print(f"    {species:<12} {count:>5}")


def print_timing_summary(seconds: list[float]) -> None:
    mean = statistics.fmean(seconds)
    std = statistics.stdev(seconds) if len(seconds) > 1 else 0.0
    print(f"Timing over {len(seconds)} run(s): mean {mean:.2f} s ± {std:.2f} s (std), "
          f"min {min(seconds):.2f} s, max {max(seconds):.2f} s, total {sum(seconds):.1f} s")


def render_gif(run_params: Task2RunParams, species_configs: dict[str, SpeciesConfig], history) -> None:
    print(f"Rendering {run_params.style} GIF for seed {run_params.seed} "
          f"({run_params.fps} fps, every {run_params.year_step} year(s)) ..."
    )

    start = time.perf_counter()
    species_names = tuple(species_configs)
    common = dict(
        history=history,
        rows=run_params.rows,
        cols=run_params.cols,
        cell_size=DEFAULT_CELL_SIZE,
        species_names=species_names,
        year_step=run_params.year_step,
        interval_ms=1000 // run_params.fps,
    )
    if run_params.style == "quadrants":
        animation_obj = animate_forest_three_part(
            **common, # type: ignore
            configs=species_configs,
            shade_by_height=not run_params.no_height_shading,
        )
    elif run_params.style == "heatmap":
        max_height_classes = (
            None if run_params.no_height_shading
            else [species_configs[name].maximal_height_class for name in species_names]
        )
        animation_obj = animate_forest_heatmap(
            **common, # type: ignore
            show_species_shares=not run_params.no_shares,
            max_height_classes=max_height_classes,
        )
    else:
        animation_obj = animate_forest(
            **common, # type: ignore
            show_species_shares=not run_params.no_shares,
            size_by_height=not run_params.fixed_size,
        )
    run_params.out.parent.mkdir(parents=True, exist_ok=True) # type: ignore
    # Higher DPI makes individual grid cells much sharper in the larger heatmap
    save_dpi = 120 if run_params.style == "quadrants" else None
    animation_obj.save(run_params.out, writer=PillowWriter(fps=run_params.fps), dpi=save_dpi) # type: ignore
    plt.close("all")
    print(f"  wrote {run_params.out} ({run_params.out.stat().st_size / 1e6:.1f} MB) " # type: ignore
          f"in {time.perf_counter() - start:.1f} s"
    )

def prepare_and_run(run_params: Task2RunParams, species_configs: dict[str, SpeciesConfig]) -> None:
    seeds = range(run_params.seed, run_params.seed + run_params.runs)

    env = DEFAULT_ENVIRONMENT_STATE
    print(
        f"Simulating {run_params.years} years on a {run_params.rows}×{run_params.cols} grid "
        f"(Δ = {DEFAULT_CELL_SIZE:g} m, "
        f"{run_params.trees} initial trees = {100 * run_params.trees / run_params.capacity:.2f}% coverage; " # type: ignore
        f"s = {env.wind_strength}, "
        f"p_est = {env.establishment_probability}, "
        f"β = {env.shade_mortality}) "
        f"for seed(s) {seeds.start}–{seeds.stop - 1}"
    )

    first_history = None
    seconds: list[float] = []

    for run, seed in enumerate(seeds, start=1):
        history, elapsed = run_seed(run_params=run_params, species_configs=species_configs, seed=seed, run_idx=run)
        seconds.append(elapsed)
        if first_history is None:
            first_history = history

    print_timing_summary(seconds)

    print(f"Final composition for seed {run_params.seed}:")
    print_final_composition(first_history, run_params.capacity) # type: ignore

    if not run_params.no_gif:
        render_gif(run_params, species_configs, first_history)


def main() -> None:
    species_configs = load_species_configs_from_csv(SPECIES_CSV)

    args = parse_args()
    run_params = Task2RunParams(
        rows=args.rows,
        cols=args.cols,
        years=args.years,
        year_step=args.year_step,
        trees=args.trees,
        seed=args.seed,
        runs=args.runs,
        fps=args.fps,
        style=args.style,
        no_height_shading=args.no_height_shading,
        no_shares=args.no_shares,
        fixed_size=args.fixed_size,
        no_gif=args.no_gif,
        out=args.out
    )
    prepare_and_run(run_params, species_configs)

if __name__ == "__main__":
    main()