import math
from collections.abc import Mapping
from enum import StrEnum

import numpy as np

import tree_propagation.type_validation as validation
from tree_propagation.agent import TreeAgent
from tree_propagation.species_config import SpeciesConfig
from tree_propagation.types import AgentStatus

Cell = tuple[int, int]

DEFAULT_CELL_SIZE = 5.0

MOORE_OFFSETS: tuple[Cell, ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


class SpeciesSampling(StrEnum):
    RANDOM = "random"
    EQUAL = "equal"
    STRATIFIED = "stratified"


class ForestGrid:
    """Rectangular forest with at most one tree per cell."""

    def __init__(
        self,
        rows: int,
        cols: int,
        cell_size: float = DEFAULT_CELL_SIZE,
    ) -> None:

        for name, value in (("rows", rows), ("cols", cols)):
            if not validation.is_strict_int(value) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if not validation.is_positive_finite(cell_size):
            raise ValueError("cell_size must be positive and finite.")

        self.rows = rows
        self.cols = cols
        self.cell_size = float(cell_size)

        self._trees: dict[Cell, TreeAgent] = {}

    def __len__(self) -> int:
        return len(self._trees)

    def position_to_cell(self, x: float, y: float) -> Cell:
        """Map metre coordinates to grid indices."""

        if not validation.is_finite_real(x) or not validation.is_finite_real(y):
            raise ValueError("Coordinates must be finite real numbers.")

        return (
            math.floor(y / self.cell_size),
            math.floor(x / self.cell_size),
        )

    def positions_to_cells(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised `position_to_cell`: map metre coordinate arrays to ``(rows, cols)`` index arrays.

        Indices may fall outside the grid; use `in_bounds_mask` to filter them.
        """

        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)

        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            raise ValueError("Coordinates must be finite real numbers.")

        return (
            np.floor(ys / self.cell_size).astype(np.intp),
            np.floor(xs / self.cell_size).astype(np.intp),
        )

    def in_bounds_mask(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Vectorised `in_bounds` for arrays of row and column indices."""

        return (rows >= 0) & (rows < self.rows) & (cols >= 0) & (cols < self.cols)

    def occupancy_grid(self) -> np.ndarray:
        """Boolean ``(rows, cols)`` array, True where a cell holds a tree."""

        occupied = np.zeros((self.rows, self.cols), dtype=bool)

        if self._trees:
            rows, cols = zip(*self._trees, strict=True)
            occupied[list(rows), list(cols)] = True

        return occupied

    def in_bounds(self, cell: Cell) -> bool:
        row, col = cell

        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
        )

    def cell_center(self, cell: Cell) -> tuple[float, float]:
        """Return the centre of a cell in metres."""

        if not self.in_bounds(cell):
            raise ValueError("Cell is outside the forest.")

        row, col = cell

        return (
            (col + 0.5) * self.cell_size,
            (row + 0.5) * self.cell_size,
        )

    def get_tree(self, cell: Cell) -> TreeAgent | None:
        return self._trees.get(cell)

    def is_occupied(self, cell: Cell) -> bool:
        return cell in self._trees

    def add_tree(self, tree: TreeAgent) -> None:
        cell = self.position_to_cell(tree.x, tree.y)

        if not self.in_bounds(cell):
            raise ValueError("Tree is outside the forest.")

        if self.is_occupied(cell):
            raise ValueError("Cell is already occupied.")

        if tree.status != AgentStatus.ALIVE:
            raise ValueError("Cannot add a dead tree.")

        self._trees[cell] = tree

    def remove_tree(self, cell: Cell) -> TreeAgent | None:
        return self._trees.pop(cell, None)

    def trees(self) -> tuple[TreeAgent, ...]:
        """Return a snapshot of the population membership."""

        return tuple(self._trees.values())

    def tree_cells(self) -> tuple[tuple[Cell, TreeAgent], ...]:
        """Return a snapshot of ``(cell, tree)`` pairs, in the same order as `trees()`."""

        return tuple(self._trees.items())

    """ === Moore Neighbourhood and Shade Methods === """
    def neighbours(self, cell: Cell) -> tuple[Cell, ...]:
        """Return valid cells in the Moore neighbourhood."""

        if not self.in_bounds(cell):
            raise ValueError("Cell is outside the forest.")

        row, col = cell
        neighbours = []

        for dr, dc in MOORE_OFFSETS:
            neighbour = (row + dr, col + dc)

            if self.in_bounds(neighbour):
                neighbours.append(neighbour)

        return tuple(neighbours)

    def calculate_shade(self, cell: Cell) -> float:
        """Calculate shade from taller neighbouring trees."""

        tree = self.get_tree(cell)

        height_class = (
            tree.height_class if tree is not None else 0
        )

        taller_neighbours = 0

        for neighbour in self.neighbours(cell):
            neighbour_tree = self.get_tree(neighbour)

            if (
                neighbour_tree is not None
                and neighbour_tree.height_class > height_class
            ):
                taller_neighbours += 1

        return taller_neighbours / len(MOORE_OFFSETS)

    def height_grid(self) -> np.ndarray:
        """Integer ``(rows, cols)`` array of height classes, ``-1`` for empty cells."""

        heights = np.full((self.rows, self.cols), -1, dtype=np.int64)

        for (row, col), tree in self._trees.items():
            heights[row, col] = tree.height_class

        return heights

    def shade_grid(self) -> np.ndarray:
        """Vectorised `calculate_shade` for every cell: float ``(rows, cols)`` array of S ∈ [0, 1].

        S is the fraction of the 8 Moore neighbours holding a tree taller than the cell's own tree.
        An empty cell compares against height 0, so every neighbour with k ≥ 1 counts. Neighbours
        outside the grid count as empty; the denominator is always 8.
        """

        heights = self.height_grid()
        own_height = np.maximum(heights, 0)

        # Pad with empty cells (-1), which are never taller than anything.
        padded = np.pad(heights, 1, constant_values=-1)
        taller = np.zeros((self.rows, self.cols), dtype=np.int64)

        for dr, dc in MOORE_OFFSETS:
            neighbour = padded[1 + dr: 1 + dr + self.rows, 1 + dc: 1 + dc + self.cols]
            taller += neighbour > own_height

        return taller / len(MOORE_OFFSETS)
    """ =================================== """

    @classmethod
    def random(
        cls,
        rows: int,
        cols: int,
        num_trees: int,
        configs: Mapping[str, SpeciesConfig],
        rng: np.random.Generator,
        cell_size: float = DEFAULT_CELL_SIZE,
        species_sampling: SpeciesSampling | str = SpeciesSampling.EQUAL,
    ) -> "ForestGrid":

        forest = cls(rows, cols, cell_size)
        sampling = SpeciesSampling(species_sampling)

        if (
            not validation.is_strict_int(num_trees)
            or not 0 <= num_trees <= rows * cols
        ):
            raise ValueError(
                "num_trees must be between zero and grid capacity."
            )

        if num_trees == 0:
            return forest

        species = tuple(configs.values())
        n_species = len(species)

        if not n_species:
            raise ValueError("At least one species is required.")

        if sampling == SpeciesSampling.EQUAL:
            per_species = num_trees // n_species
            if per_species == 0:
                raise ValueError(
                    f"num_trees ({num_trees}) must be at least the number of species ({n_species}) "
                    "when species_sampling is SpeciesSampling.EQUAL."
                )
            species_indices = np.repeat(np.arange(n_species), per_species)
            rng.shuffle(species_indices)
        elif sampling == SpeciesSampling.STRATIFIED:
            base_order = np.arange(n_species)
            rng.shuffle(base_order)
            species_indices = np.resize(base_order, num_trees)
            rng.shuffle(species_indices)
        else:
            species_indices = rng.integers(n_species, size=num_trees)

        selected_cells = rng.choice(
            rows * cols,
            size=len(species_indices),
            replace=False,
        )

        for index, sp_idx in zip(selected_cells, species_indices, strict=True):
            cell = divmod(int(index), cols)

            config = species[int(sp_idx)]

            height_class = int(
                rng.integers(1, config.maximal_height_class + 1)
            )

            age = height_class * config.years_per_height_class

            x, y = forest.cell_center(cell)

            tree = TreeAgent.from_age(
                species_config=config,
                age=age,
                x=x,
                y=y,
            )

            forest.add_tree(tree)

        return forest