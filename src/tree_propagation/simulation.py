import multiprocessing
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TypeVar

import numpy as np

import tree_propagation.type_validation as type_validation
from tree_propagation.agent import TreeAgent
from tree_propagation.consts import DEFAULT_HEIGHT_CLASS, DEFAULT_RANDOM_SEED
from tree_propagation.dispersal import compute_mean_dispersal_distance, sample_dispersal_offsets
from tree_propagation.environment import DEFAULT_ENVIRONMENT_STATE, EnvironmentState
from tree_propagation.establishment import SeedBatch, establish_seeds
from tree_propagation.forest import DEFAULT_CELL_SIZE, ForestGrid
from tree_propagation.metrics_tracker import MonteCarloMetricsTracker, RunMetricsTracker, edge_distance_counts
from tree_propagation.models import (
    DispersalHistory,
    ForestSnapshot,
    ForestYearStatistics,
    SeedShadowResult,
    TreeSnapshot,
)
from tree_propagation.species_config import SpeciesConfig

DEFAULT_SEED_DISPERSAL_SIMULATION_INSTANCES = 1000
DEFAULT_FOREST_SIMULATION_YEARS = 250


@dataclass(frozen=True)
class SeedDispersalSimulationParams:
    config: SpeciesConfig
    environment_state: EnvironmentState = DEFAULT_ENVIRONMENT_STATE
    height_class: int = DEFAULT_HEIGHT_CLASS
    num_instances: int = DEFAULT_SEED_DISPERSAL_SIMULATION_INSTANCES
    seed: int = DEFAULT_RANDOM_SEED


class SeedDispersalSimulation:
    def __init__(self, params: SeedDispersalSimulationParams, rng: np.random.Generator | None = None):
        self.params = params
        self.rng = rng if rng is not None else np.random.default_rng(params.seed)
        self.agent = TreeAgent.from_height_class(
            species_config=params.config,
            height_class=params.height_class,
            x=0.0,
            y=0.0,
        )
        self.history = DispersalHistory()
        self.current_step = 0

    def step(self) -> None:
        self.agent.produce_seeds(rng=self.rng)
        self.agent.disperse_seeds(
            rng=self.rng,
            environment_state=self.params.environment_state,
            history=self.history,
            step=self.current_step,
        )
        self.current_step += 1

    def run(self) -> SeedShadowResult:
        while self.current_step < self.params.num_instances:
            self.step()

        return SeedShadowResult.from_history(
            species=self.params.config.species_name,
            dispersal_type=self.params.config.dispersal_type,
            theoretical_mean_radius=self.agent.mean_dispersal_distance(self.params.environment_state),
            history=self.history,
        )

### ===== Forest Simulation ===== ###

@dataclass(frozen=True)
class ForestSimulationParams:
    environment_state: EnvironmentState = DEFAULT_ENVIRONMENT_STATE
    num_years: int = DEFAULT_FOREST_SIMULATION_YEARS
    seed: int = DEFAULT_RANDOM_SEED

    def __post_init__(self):
        if not (
            type_validation.is_strict_int(self.num_years)
            and self.num_years >= 0
        ):
            raise ValueError(
                "'num_years' must be a non-negative integer."
            )

def produce_and_disperse_seeds(
    trees: Sequence[TreeAgent],
    environment_state: EnvironmentState,
    rng: np.random.Generator,
) -> SeedBatch:
    """Spec steps 1–2 (seed production and dispersal) for a whole population, batched.

    Same model as calling `TreeAgent.produce_seeds` and `TreeAgent.disperse_seeds` per tree:
    a tree with ``age ≥ A`` and ``k ≥ 1`` produces ``N ~ Poisson(φ · k)`` seeds, each flying an
    ``Exp(r̄)`` distance (r̄ from species and k) in a wind-rose or uniform direction, starting from
    the parent's exact ``(x, y)``. Trees sharing (species, k) share r̄, so their seeds are sampled
    in one call per group instead of one call per tree. Only the order of random draws differs
    from the per-tree formulation, not the distributions. Agents' `seeds` attributes are not used.
    """

    if not trees:
        return SeedBatch.empty()

    num_trees = len(trees)
    species_configs: list[SpeciesConfig] = []
    index_by_name: dict[str, int] = {}

    species_idx = np.empty(num_trees, dtype=np.intp)
    heights = np.empty(num_trees, dtype=np.int64)
    xs = np.empty(num_trees, dtype=float)
    ys = np.empty(num_trees, dtype=float)
    mean_seeds = np.zeros(num_trees, dtype=float)

    for i, tree in enumerate(trees):
        config = tree.species_config
        idx = index_by_name.get(config.species_name)
        if idx is None:
            idx = index_by_name[config.species_name] = len(species_configs)
            species_configs.append(config)

        species_idx[i] = idx
        heights[i] = tree.height_class
        xs[i] = tree.x
        ys[i] = tree.y
        if tree.is_mature and tree.height_class > 0:
            mean_seeds[i] = tree.height_adjusted_fecundity

    # Step 1: seed production in one draw, for fertile trees only (immature or k = 0 trees make none).
    counts = np.zeros(num_trees, dtype=np.int64)
    fertile = np.flatnonzero(mean_seeds > 0)
    if fertile.size:
        counts[fertile] = rng.poisson(mean_seeds[fertile])
    producing = np.flatnonzero(counts)

    if producing.size == 0:
        return SeedBatch.empty()

    # Step 2: group producing trees by (species, height class); one dispersal sample per group.
    group_key = species_idx[producing] * (int(heights.max()) + 1) + heights[producing]
    order = np.argsort(group_key, kind="stable")
    members_sorted = producing[order]
    _, group_start = np.unique(group_key[order], return_index=True)
    group_end = np.append(group_start[1:], members_sorted.size)

    idx_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for start, end in zip(group_start.tolist(), group_end.tolist(), strict=True):
        members = members_sorted[start:end]
        group_species = int(species_idx[members[0]])
        config = species_configs[group_species]
        seeds_per_parent = counts[members]
        total = int(seeds_per_parent.sum())

        mean_distance = compute_mean_dispersal_distance(
            config=config,
            height_class=int(heights[members[0]]),
            environment=environment_state,
        )
        dx, dy, _ = sample_dispersal_offsets(
            count=total,
            mean_distance=mean_distance,
            dispersal_type=config.dispersal_type,
            rng=rng,
            wind_rose=environment_state.wind_rose,
        )

        idx_parts.append(np.full(total, group_species, dtype=np.intp))
        x_parts.append(np.repeat(xs[members], seeds_per_parent) + dx)
        y_parts.append(np.repeat(ys[members], seeds_per_parent) + dy)

    return SeedBatch(
        species_configs=tuple(species_configs),
        species_idx=np.concatenate(idx_parts),
        x=np.concatenate(x_parts),
        y=np.concatenate(y_parts),
    )


class ForestSimulation:
    """Annual agent-based simulation of a forest."""

    def __init__(
        self,
        forest: ForestGrid,
        params: ForestSimulationParams,
        rng: np.random.Generator | None = None,
    ):
        self.forest = forest
        self.params = params

        self.rng = (
            rng if rng is not None
            else np.random.default_rng(params.seed)
        )

        self.current_year = 0

        self.history: list[ForestSnapshot] = []
        self.statistics: list[ForestYearStatistics] = []

        self._record_snapshot()

    def _record_snapshot(self) -> None:
        """Record the current forest without mutable agent references."""

        trees = tuple(
            TreeSnapshot(
                species=tree.species_config.species_name,
                age=tree.age,
                height_class=tree.height_class,
                x=tree.x,
                y=tree.y,
            )
            for tree in self.forest.trees()
        )

        self.history.append(
            ForestSnapshot(
                year=self.current_year,
                trees=trees,
            )
        )

    def _produce_and_disperse_seeds(self) -> SeedBatch:
        """Produce and disperse seeds from the current population (state at the start of the year)."""

        return produce_and_disperse_seeds(
            trees=self.forest.trees(),
            environment_state=self.params.environment_state,
            rng=self.rng,
        )

    def _establish_seeds(
        self,
        seeds: SeedBatch,
    ) -> tuple[TreeAgent, ...]:
        """Establish seeds on empty forest cells."""

        return establish_seeds(
            forest=self.forest,
            seeds=seeds,
            environment_state=self.params.environment_state,
            rng=self.rng,
        )

    def _grow_trees(self) -> None:
        """Grow every tree by one year."""

        for tree in self.forest.trees():
            tree.grow()

    def _apply_mortality(self) -> int:
        """Evaluate mortality simultaneously and remove dead trees."""

        # Phase 1: shade S of every cell, from the state before anyone dies.
        shade = self.forest.shade_grid()

        # Phase 2: Evaluate mortality.
        dead_cells = []

        for cell, tree in self.forest.tree_cells():
            died = tree.die(
                rng=self.rng,
                shade=float(shade[cell]),
                environment_state=self.params.environment_state,
            )

            if died:
                dead_cells.append(cell)

        # Phase 3: Remove dead trees.
        for cell in dead_cells:
            self.forest.remove_tree(cell)

        return len(dead_cells)

    def step(self) -> ForestYearStatistics:
        """Simulate one complete year."""

        seeds = self._produce_and_disperse_seeds()

        rows, cols = self.forest.positions_to_cells(seeds.x, seeds.y)
        outside = ~self.forest.in_bounds_mask(rows, cols)

        newborns = self._establish_seeds(seeds)

        self._grow_trees()

        deaths = self._apply_mortality()

        self.current_year += 1

        statistics = ForestYearStatistics(
            year=self.current_year,
            seeds_produced=len(seeds),
            births=len(newborns),
            deaths=deaths,
            population=len(self.forest),
            seeds_outside=int(np.count_nonzero(outside)),
            seeds_produced_by_species=seeds.species_counts(),
            seeds_outside_by_species=seeds.species_counts(outside),
        )

        self.statistics.append(statistics)
        self._record_snapshot()

        return statistics

    def run(self) -> tuple[ForestSnapshot, ...]:
        """Run the simulation until the configured final year."""

        while self.current_year < self.params.num_years:
            self.step()

        return tuple(self.history)


# ===== Monte Carlo runner ===== #
# Independent forest runs (one seed each), optionally in parallel worker processes, collected into a
# `MonteCarloMetricsTracker`. Initial forests are built by a *forest factory*: a callable
# ``factory(rng) -> ForestGrid`` called with the run's generator, so the initial configuration and the
# dynamics share one random stream per seed. For parallel runs the factory must be picklable (a
# module-level function, a `functools.partial` of one, or a dataclass such as `RandomForestFactory`);
# lambdas and functions defined in a notebook do not work, because workers are started with ``spawn``
# on every platform (forking a process that runs numpy threads can deadlock).

ForestFactory = Callable[[np.random.Generator], ForestGrid]
SettingKey = TypeVar("SettingKey", bound=Hashable)


@dataclass(frozen=True)
class RandomForestFactory:
    """Picklable factory for a random initial forest (`ForestGrid.random`), as in Tasks 2–4."""

    rows: int
    cols: int
    num_trees: int
    configs: Mapping[str, SpeciesConfig]
    cell_size: float = DEFAULT_CELL_SIZE

    def __call__(self, rng: np.random.Generator) -> ForestGrid:
        return ForestGrid.random(self.rows, self.cols, self.num_trees, self.configs, rng, self.cell_size)


def run_single(
    forest_factory: ForestFactory,
    seed: int,
    num_years: int,
    species_names: Sequence[str],
    environment_state: EnvironmentState = DEFAULT_ENVIRONMENT_STATE,
    edge_years: Sequence[int] = (),
) -> RunMetricsTracker:
    """
    One run: build the initial forest with `seed`, simulate `num_years` and record every year.

    At each of `edge_years` the trees per species by distance to the grid edge are recorded too
    (`edge_distance_counts`, see `RunMetricsTracker.edge_counts`).

    Only the per-year species counts and seed statistics (seeds produced and lost outside the grid,
    per species) are kept; the simulation's snapshots are discarded as soon as they are recorded,
    so memory does not grow with the number of years.
    """

    rng = np.random.default_rng(seed)
    forest = forest_factory(rng)
    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(environment_state=environment_state, num_years=num_years, seed=seed),
        rng=rng,
    )

    edge_years = set(edge_years)
    if any(not 0 <= year <= num_years for year in edge_years):
        raise ValueError(f"edge_years must lie between 0 and {num_years}.")

    tracker = RunMetricsTracker(species_names, capacity=forest.rows * forest.cols)

    def record(statistics: ForestYearStatistics | None) -> None:
        snapshot = simulation.history[-1]
        tracker.record(snapshot, statistics)
        if snapshot.year in edge_years:
            tracker.record_edge_counts(snapshot.year, edge_distance_counts(snapshot, simulation.forest, species_names))
        simulation.history.clear()

    record(None)
    while simulation.current_year < num_years:
        record(simulation.step())

    return tracker


def _run_job(
    forest_factory: ForestFactory,
    num_years: int,
    species_names: tuple[str, ...],
    edge_years: tuple[int, ...],
    job: tuple[EnvironmentState, int],
) -> RunMetricsTracker:
    """One (environment, seed) job of a sweep; module-level so worker processes can unpickle it."""

    environment_state, seed = job
    return run_single(forest_factory, seed, num_years, species_names, environment_state, edge_years)


def run_monte_carlo_sweep(
    forest_factory: ForestFactory,
    environments: Mapping[SettingKey, EnvironmentState],
    seeds: Iterable[int],
    num_years: int,
    species_names: Sequence[str],
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
    edge_years: Sequence[int] = (),
) -> dict[SettingKey, MonteCarloMetricsTracker]:
    """
    Monte Carlo runs for several parameter settings: every seed under every environment.

    `environments` maps a key of your choice (e.g. ``(s, beta)``) to the environment of that
    setting; the result maps the same keys to the runs of that setting, in seed order. All runs of
    all settings share one pool of `workers` processes, so no worker idles while a setting finishes.
    Each run depends only on its environment and seed, so the result is the same for any number of
    workers. `progress(done, total)` is called after each finished run. At each of `edge_years` the
    runs also record their edge-distance counts (see `run_single`).
    """

    seeds = list(seeds)
    if not seeds:
        raise ValueError("At least one seed is required.")
    if not environments:
        raise ValueError("At least one parameter setting is required.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")

    species_names = tuple(species_names)
    keys = [key for key in environments for _ in seeds]
    jobs = [(environment, seed) for environment in environments.values() for seed in seeds]
    run = partial(_run_job, forest_factory, num_years, species_names, tuple(edge_years))

    def collect(results: Iterable[RunMetricsTracker]) -> list[RunMetricsTracker]:
        collected = []
        for tracker in results:
            collected.append(tracker)
            if progress is not None:
                progress(len(collected), len(jobs))
        return collected

    if workers == 1:
        runs = collect(map(run, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            runs = collect(executor.map(run, jobs))

    sweep: dict[SettingKey, MonteCarloMetricsTracker] = {}
    for key, (_, seed), tracker in zip(keys, jobs, runs, strict=True):
        if key not in sweep:
            sweep[key] = MonteCarloMetricsTracker(species_names, tracker.capacity)
        sweep[key].add_run(tracker, seed=seed)
    return sweep


def run_monte_carlo(
    forest_factory: ForestFactory,
    seeds: Iterable[int],
    num_years: int,
    species_names: Sequence[str],
    environment_state: EnvironmentState = DEFAULT_ENVIRONMENT_STATE,
    workers: int = 1,
    edge_years: Sequence[int] = (),
) -> MonteCarloMetricsTracker:
    """
    Independent runs, one per seed, aggregated in seed order: `run_monte_carlo_sweep` for a single
    parameter setting.
    """

    sweep = run_monte_carlo_sweep(
        forest_factory, {None: environment_state}, seeds, num_years, species_names, workers=workers,
        edge_years=edge_years,
    )
    return sweep[None]
