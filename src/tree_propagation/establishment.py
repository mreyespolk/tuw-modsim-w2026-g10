from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

import tree_propagation.type_validation as type_validation
from tree_propagation.agent import TreeAgent
from tree_propagation.environment import EnvironmentState
from tree_propagation.forest import ForestGrid
from tree_propagation.species_config import SpeciesConfig


@dataclass(frozen=True)
class Seed:
    """A dispersed seed with a species and landing position."""

    species_config: SpeciesConfig
    x: float
    y: float


@dataclass(frozen=True, eq=False)
class SeedBatch:
    """All seeds dispersed in one year, stored as parallel arrays instead of one object per seed.

    Seed ``i`` has species ``species_configs[species_idx[i]]`` and exact landing position
    ``(x[i], y[i])`` in metres.
    """

    species_configs: tuple[SpeciesConfig, ...]
    species_idx: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def __post_init__(self) -> None:
        for name in ("species_idx", "x", "y"):
            if getattr(self, name).ndim != 1:
                raise ValueError(f"'{name}' must be a 1-D array.")

        if not (len(self.species_idx) == len(self.x) == len(self.y)):
            raise ValueError("'species_idx', 'x' and 'y' must have the same length.")

        if len(self.species_idx) and not (
            0 <= self.species_idx.min() and self.species_idx.max() < len(self.species_configs)
        ):
            raise ValueError("'species_idx' must index into 'species_configs'.")

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> Seed:
        return Seed(
            species_config=self.species_configs[int(self.species_idx[i])],
            x=float(self.x[i]),
            y=float(self.y[i]),
        )

    def __iter__(self) -> Iterator[Seed]:
        return (self[i] for i in range(len(self)))

    def species_counts(self, mask: np.ndarray | None = None) -> dict[str, int]:
        """Number of seeds per species name, optionally only those where boolean `mask` is True.

        Species without any (selected) seed are omitted.
        """

        idx = self.species_idx if mask is None else self.species_idx[mask]
        counts = np.bincount(idx, minlength=len(self.species_configs))
        return {
            config.species_name: int(count)
            for config, count in zip(self.species_configs, counts, strict=True)
            if count
        }

    @classmethod
    def from_dispersals(
        cls,
        dispersals: Iterable[tuple[SpeciesConfig, np.ndarray, np.ndarray]],
    ) -> "SeedBatch":
        """Concatenate per-parent landing arrays ``(species_config, x_land, y_land)`` into one batch."""

        species_configs: list[SpeciesConfig] = []
        index_by_name: dict[str, int] = {}
        idx_parts: list[np.ndarray] = []
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []

        for config, xs, ys in dispersals:
            if len(xs) == 0:
                continue

            idx = index_by_name.get(config.species_name)
            if idx is None:
                idx = index_by_name[config.species_name] = len(species_configs)
                species_configs.append(config)

            idx_parts.append(np.full(len(xs), idx, dtype=np.intp))
            x_parts.append(np.asarray(xs, dtype=float))
            y_parts.append(np.asarray(ys, dtype=float))

        if not idx_parts:
            return cls.empty()

        return cls(
            species_configs=tuple(species_configs),
            species_idx=np.concatenate(idx_parts),
            x=np.concatenate(x_parts),
            y=np.concatenate(y_parts),
        )

    @classmethod
    def from_seeds(cls, seeds: Iterable[Seed]) -> "SeedBatch":
        """Build a batch from individual seeds (convenient for small hand-written cases)."""

        return cls.from_dispersals(
            (seed.species_config, np.array([seed.x]), np.array([seed.y]))
            for seed in seeds
        )

    @classmethod
    def empty(cls) -> "SeedBatch":
        return cls(
            species_configs=(),
            species_idx=np.array([], dtype=np.intp),
            x=np.array([], dtype=float),
            y=np.array([], dtype=float),
        )

def establishment_probability(
    species_config: SpeciesConfig,
    shade: float,
    environment_state: EnvironmentState,
) -> float:
    """Calculate establishment probability under the given shade."""

    if not (
        type_validation.is_finite_real(shade)
        and 0 <= shade <= 1
    ):
        raise ValueError("'shade' must be between 0 and 1.")

    return (
        environment_state.establishment_probability
        * (1 - (1 - species_config.shade_tolerance) * shade)
    )

def establish_seeds(
    forest: ForestGrid,
    seeds: SeedBatch | Iterable[Seed],
    environment_state: EnvironmentState,
    rng: np.random.Generator,
) -> tuple[TreeAgent, ...]:
    """Establish seeds simultaneously on empty forest cells (spec step 3), vectorised over seeds.

    `seeds` is normally the year's `SeedBatch`; an iterable of `Seed` is converted to one.

    Seeds outside the grid or on occupied cells are lost. Each remaining seed establishes with
    probability ``p_est · (1 − (1 − τ) · S)`` (see `establishment_probability`). If several seeds
    establish in one cell, one of them is chosen uniformly at random. Newborns are placed at the
    exact landing position of the winning seed.

    Random draws happen in the same order as a per-seed loop would make them (one uniform per
    candidate seed in batch order, then one integer per contested cell in order of its first
    successful seed), so results are reproducible against the simple loop formulation.
    """

    if not isinstance(seeds, SeedBatch):
        seeds = SeedBatch.from_seeds(seeds)

    if len(seeds) == 0:
        return ()

    # Phase 1a: map seeds to cells; drop seeds outside the grid or on occupied cells.
    rows, cols = forest.positions_to_cells(seeds.x, seeds.y)

    candidate = np.flatnonzero(forest.in_bounds_mask(rows, cols))
    candidate = candidate[~forest.occupancy_grid()[rows[candidate], cols[candidate]]]

    if candidate.size == 0:
        return ()

    cell_ids = rows[candidate] * forest.cols + cols[candidate]

    # Phase 1b: shade S of each candidate cell (from the whole-grid shade), then probability per seed.
    shade = forest.shade_grid()[rows[candidate], cols[candidate]]

    shade_tolerance = np.array(
        [config.shade_tolerance for config in seeds.species_configs]
    )[seeds.species_idx[candidate]]

    probability = (
        environment_state.establishment_probability
        * (1 - (1 - shade_tolerance) * shade)
    )

    established = rng.random(candidate.size) < probability

    successful = candidate[established]      # seed indices into `seeds`
    successful_cells = cell_ids[established]

    if successful.size == 0:
        return ()

    # Phase 2: resolve competition. Group successful seeds by cell (stable, so each group keeps
    # batch order), visit cells in order of their first successful seed, and pick one per cell.
    order = np.argsort(successful_cells, kind="stable")
    _, group_start, group_size = np.unique(
        successful_cells[order], return_index=True, return_counts=True
    )
    visit = np.argsort(order[group_start])

    picks = rng.integers(group_size[visit])
    winners = successful[order[group_start[visit] + picks]]

    newborns: list[TreeAgent] = []

    for seed_index in winners.tolist():
        winner = seeds[seed_index]

        tree = TreeAgent.newborn(
            species_config=winner.species_config,
            x=winner.x,
            y=winner.y,
        )

        forest.add_tree(tree)
        newborns.append(tree)

    return tuple(newborns)
