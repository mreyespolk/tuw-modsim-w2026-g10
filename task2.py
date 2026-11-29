import argparse
import statistics
import time
from pathlib import Path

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
from tree_propagation.visualization.matplot import animate_forest, animate_forest_heatmap

SPECIES_CSV = Path("data/tree_species_config.csv")
DEFAULT_OUTPUT_DIR = Path("outputs")

DEFAULT_ROWS = 100
DEFAULT_COLS = 100
# Initial share of occupied cells, in percent
DEFAULT_INITIAL_COVERAGE_PCT = 7.5


def initial_tree_count(coverage_pct: float, capacity: int) -> int:
    """Number of initial trees for a coverage percentage of a grid with `capacity` cells."""
    return min(capacity, round(coverage_pct / 100 * capacity))


def default_output_path(args: argparse.Namespace) -> Path:
    """GIF path named after the parameters that produced it, e.g.
    ``outputs/task2_heatmap_100x100_250y_750trees_seed42_step1_10fps.gif``.

    Optional flags that change the picture are appended (``_noshade``, ``_noshares``, ``_fixedsize``).
    """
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
    if args.style == "heatmap" and args.no_height_shading:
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
    add("--style", choices=("heatmap", "scatter"), default="heatmap",
        help="heatmap: filled cells, readable on large grids; scatter: one marker per tree (default: %(default)s)")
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
    args: argparse.Namespace, configs: dict[str, SpeciesConfig], seed: int
) -> tuple[tuple[ForestSnapshot, ...], float]:
    """Run one simulation from a fresh random forest; return its history and the run time in seconds."""

    # One generator for both the initial forest and the dynamics, as in the app.
    rng = np.random.default_rng(seed)
    forest = ForestGrid.random(
        rows=args.rows,
        cols=args.cols,
        num_trees=args.trees,
        configs=configs,
        rng=rng,
        cell_size=DEFAULT_CELL_SIZE,
    )
    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(
            environment_state=DEFAULT_ENVIRONMENT_STATE,
            num_years=args.years,
            seed=seed,
        ),
        rng=rng,
    )

    start = time.perf_counter()
    history = simulation.run()
    return history, time.perf_counter() - start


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


def render_gif(args: argparse.Namespace, configs: dict[str, SpeciesConfig], history) -> None:
    print(f"Rendering {args.style} GIF for seed {args.seed} ({args.fps} fps, every {args.year_step} year(s)) ...")
    start = time.perf_counter()
    species_names = tuple(configs)
    common = dict(
        history=history,
        rows=args.rows,
        cols=args.cols,
        cell_size=DEFAULT_CELL_SIZE,
        species_names=species_names,
        year_step=args.year_step,
        interval_ms=1000 // args.fps,
        show_species_shares=not args.no_shares,
    )
    if args.style == "heatmap":
        max_height_classes = (
            None if args.no_height_shading
            else [configs[name].maximal_height_class for name in species_names]
        )
        animation = animate_forest_heatmap(**common, max_height_classes=max_height_classes)
    else:
        animation = animate_forest(**common, size_by_height=not args.fixed_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    animation.save(args.out, writer=PillowWriter(fps=args.fps))
    plt.close("all")
    print(f"  wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - start:.1f} s")


def main() -> None:
    args = parse_args()
    configs = load_species_configs_from_csv(SPECIES_CSV)
    capacity = args.rows * args.cols
    seeds = range(args.seed, args.seed + args.runs)

    env = DEFAULT_ENVIRONMENT_STATE
    print(
        f"Simulating {args.years} years on a {args.rows}×{args.cols} grid "
        f"(Δ = {DEFAULT_CELL_SIZE:g} m, {args.trees} initial trees = {100 * args.trees / capacity:.2f}% coverage; "
        f"s = {env.wind_strength}, p_est = {env.establishment_probability}, β = {env.shade_mortality}) "
        f"for seed(s) {seeds.start}–{seeds.stop - 1}"
    )

    first_history = None
    seconds: list[float] = []

    for run, seed in enumerate(seeds, start=1):
        history, elapsed = run_simulation(args, configs, seed)
        seconds.append(elapsed)
        final = history[-1]
        top_species, top_count = max(final.species_counts.items(), key=lambda item: item[1], default=("—", 0))
        print(f"  run {run:>2}/{args.runs}  seed {seed:>4}  {elapsed:6.2f} s  "
              f"final population {final.population:>5}  (top: {top_species} {top_count})")
        if first_history is None:
            first_history = history

    print_timing_summary(seconds)

    print(f"Final composition for seed {args.seed}:")
    print_final_composition(first_history, capacity)

    if not args.no_gif:
        render_gif(args, configs, first_history)


if __name__ == "__main__":
    main()
