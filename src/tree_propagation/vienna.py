"""Vienna tree register (Baumkataster, Task 5): load the preprocessed CSV and turn it into a `ForestGrid`."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tree_propagation.agent import TreeAgent
from tree_propagation.forest import DEFAULT_CELL_SIZE, ForestGrid
from tree_propagation.species_config import SpeciesConfig

VIENNA_TREE_COLUMNS: tuple[str, ...] = ("district", "x_m", "y_m", "species", "height_class")


def load_vienna_trees(path: str | Path, districts: int | Iterable[int] | None = None) -> pd.DataFrame:
    """Read ``trees_vienna.csv`` (one row per tree: district, x/y in metres east/north, species, height class).

    With `districts`, keep only the trees of that district (or those districts). The index is reset.
    """

    trees = pd.read_csv(path)

    missing = set(VIENNA_TREE_COLUMNS) - set(trees.columns)
    if missing:
        raise ValueError(f"Tree register is missing columns: {sorted(missing)}")

    trees = trees.loc[:, list(VIENNA_TREE_COLUMNS)]

    if districts is not None:
        trees = select_districts(trees, districts)

    return trees.reset_index(drop=True)


def select_districts(trees: pd.DataFrame, districts: int | Iterable[int]) -> pd.DataFrame:
    """Trees of one district (or several), in register order with a fresh index."""

    wanted = [districts] if isinstance(districts, int) else list(districts)
    return trees[trees["district"].isin(wanted)].reset_index(drop=True)


def load_district_names(path: str | Path) -> dict[int, str]:
    """District number → name from ``vienna_districts.csv`` (columns ``id``, ``name``)."""

    districts = pd.read_csv(path)
    return dict(zip(districts["id"].astype(int), districts["name"], strict=True))


@dataclass(frozen=True)
class RegisterForest:
    """A `ForestGrid` built from the tree register.

    `origin` is the register position (metres east, north) of the grid's lower-left corner: a tree at
    register position ``(X, Y)`` stands at ``(X − origin[0], Y − origin[1])`` in the grid.
    `trees_dropped` counts trees that shared a cell with a taller (or equally tall, earlier) tree.
    """

    forest: ForestGrid
    origin: tuple[float, float]
    trees_read: int
    trees_dropped: int

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` of the grid in register metres, e.g. for ``imshow(extent=...)``."""

        x0, y0 = self.origin
        size = self.forest.cell_size
        return x0, x0 + self.forest.cols * size, y0, y0 + self.forest.rows * size

    def summary(self) -> dict[str, float]:
        """Key figures of the initialisation: trees read, dropped and placed, grid size and occupancy."""

        forest = self.forest
        cells = forest.rows * forest.cols
        return {
            "trees_read": self.trees_read,
            "trees_dropped": self.trees_dropped,
            "trees_placed": len(forest),
            "rows": forest.rows,
            "cols": forest.cols,
            "cell_size_m": forest.cell_size,
            "width_km": forest.cols * forest.cell_size / 1000,
            "height_km": forest.rows * forest.cell_size / 1000,
            "occupancy": len(forest) / cells,
        }


def forest_from_register(
    trees: pd.DataFrame,
    configs: Mapping[str, SpeciesConfig],
    cell_size: float = DEFAULT_CELL_SIZE,
) -> RegisterForest:
    """Place register trees on the smallest grid of `cell_size` cells that covers them all.

    The grid's lower-left corner is the trees' minimum position, rounded down to a multiple of
    `cell_size`. Trees keep their exact positions (shifted by that origin). A tree's age is set to
    ``a = k · T`` from its height class. If several trees fall into one cell, only the tallest is
    kept (ties: the first in `trees`); it would shade the others out.
    """

    if trees.empty:
        raise ValueError("No trees to place.")

    unknown = set(trees["species"]) - set(configs)
    if unknown:
        raise ValueError(f"Species without a configuration: {sorted(unknown)}")

    x0 = math.floor(trees["x_m"].min() / cell_size) * cell_size
    y0 = math.floor(trees["y_m"].min() / cell_size) * cell_size
    xs = trees["x_m"].to_numpy(dtype=float) - x0
    ys = trees["y_m"].to_numpy(dtype=float) - y0

    rows = math.floor(ys.max() / cell_size) + 1
    cols = math.floor(xs.max() / cell_size) + 1
    forest = ForestGrid(rows, cols, cell_size)

    # Tallest first (stable sort keeps file order among equals); the first tree in a cell wins.
    cell_rows, cell_cols = forest.positions_to_cells(xs, ys)
    order = (
        pd.DataFrame({"row": cell_rows, "col": cell_cols, "k": trees["height_class"].to_numpy()})
        .sort_values("k", ascending=False, kind="stable")
        .drop_duplicates(["row", "col"])
        .index
        .sort_values()
    )

    species = trees["species"].to_numpy()
    heights = trees["height_class"].to_numpy()

    for i in order:
        forest.add_tree(
            TreeAgent.from_height_class(
                species_config=configs[species[i]],
                height_class=int(heights[i]),
                x=xs[i],
                y=ys[i],
            )
        )

    return RegisterForest(
        forest=forest,
        origin=(float(x0), float(y0)),
        trees_read=len(trees),
        trees_dropped=len(trees) - len(order),
    )
