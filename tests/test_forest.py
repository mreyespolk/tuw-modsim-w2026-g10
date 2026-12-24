import numpy as np
import pytest

from tree_propagation.agent import TreeAgent
from tree_propagation.forest import ForestGrid
from tree_propagation.species_config import SpeciesConfig
from tree_propagation.types import DispersalType


@pytest.fixture
def config():
    return SpeciesConfig(
        species_name="Ahorn",
        dispersal_type=DispersalType.WIND,
        wind_spreading_factor=0.9,
        mean_dispersal_distance=None,
        fecundity=2.0,
        maturity_age=20,
        years_per_height_class=12,
        maximal_height_class=5,
        mean_life_span=120,
        shade_tolerance=0.8,
    )


def test_empty_forest():
    forest = ForestGrid(10, 10)

    assert len(forest) == 0


def test_position_to_cell():
    forest = ForestGrid(10, 10)

    assert forest.position_to_cell(12.4, 7.8) == (1, 2)


def test_boundaries():
    forest = ForestGrid(10, 10)

    assert forest.in_bounds((0, 0))
    assert forest.in_bounds((9, 9))

    assert not forest.in_bounds((-1, 0))
    assert not forest.in_bounds((10, 0))

    assert not forest.in_bounds(
        forest.position_to_cell(-0.1, 0)
    )

    assert not forest.in_bounds(
        forest.position_to_cell(50, 0)
    )


def test_add_tree(config):
    forest = ForestGrid(10, 10)

    tree = TreeAgent.from_age(
        config, age=25, x=12.4, y=7.8
    )

    forest.add_tree(tree)

    assert len(forest) == 1
    assert forest.is_occupied((1, 2))
    assert forest.get_tree((1, 2)) is tree

    assert tree.x == 12.4
    assert tree.y == 7.8


def test_duplicate_cell(config):
    forest = ForestGrid(10, 10)

    tree1 = TreeAgent.newborn(config, x=1, y=1)
    tree2 = TreeAgent.newborn(config, x=2, y=2)

    forest.add_tree(tree1)

    with pytest.raises(ValueError):
        forest.add_tree(tree2)


def test_remove_tree(config):
    forest = ForestGrid(10, 10)

    tree = TreeAgent.newborn(config, x=1, y=1)

    forest.add_tree(tree)
    forest.remove_tree((0, 0))

    assert len(forest) == 0
    assert not forest.is_occupied((0, 0))


def test_random_forest(config):
    forest = ForestGrid.random(
        rows=10,
        cols=10,
        num_trees=20,
        configs={"Ahorn": config},
        rng=np.random.default_rng(42),
    )

    assert len(forest) == 20

    cells = {
        forest.position_to_cell(tree.x, tree.y)
        for tree in forest.trees()
    }

    assert len(cells) == 20
    assert all(forest.in_bounds(cell) for cell in cells)


def test_excessive_population(config):
    with pytest.raises(ValueError):
        ForestGrid.random(
            rows=2,
            cols=2,
            num_trees=5,
            configs={"Ahorn": config},
            rng=np.random.default_rng(42),
        )

def test_neighbourhood():
    forest = ForestGrid(10, 10)

    assert len(forest.neighbours((5, 5))) == 8
    assert len(forest.neighbours((0, 5))) == 5
    assert len(forest.neighbours((0, 0))) == 3

    assert (5, 5) not in forest.neighbours((5, 5))

def test_shade_empty_forest():
    forest = ForestGrid(10, 10)

    assert forest.calculate_shade((5, 5)) == 0.0

def test_shade_taller_neighbours(config):
    forest = ForestGrid(10, 10)

    for cell, k in [
        ((5, 5), 2),
        ((4, 4), 4),
        ((4, 5), 3),
        ((5, 4), 1),
        ((6, 6), 2),
    ]:
        x, y = forest.cell_center(cell)

        tree = TreeAgent.from_height_class(
            species_config=config,
            height_class=k,
            x=x,
            y=y,
        )

        forest.add_tree(tree)

    assert forest.calculate_shade((5, 5)) == 2 / 8

def test_shade_empty_cell(config):
    forest = ForestGrid(10, 10)

    for cell, k in [
        ((4, 4), 3),
        ((4, 5), 1),
        ((5, 4), 0),
    ]:
        x, y = forest.cell_center(cell)

        tree = TreeAgent.from_age(
            species_config=config,
            age=k * config.years_per_height_class,
            x=x,
            y=y,
        )

        forest.add_tree(tree)

    assert forest.calculate_shade((5, 5)) == 2 / 8

def test_shade_at_boundary(config):
    forest = ForestGrid(10, 10)

    for cell in [(0, 1), (1, 0), (1, 1)]:
        x, y = forest.cell_center(cell)

        tree = TreeAgent.from_height_class(
            species_config=config,
            height_class=3,
            x=x,
            y=y,
        )

        forest.add_tree(tree)

    assert forest.calculate_shade((0, 0)) == 3 / 8


def test_positions_to_cells_matches_scalar_mapping():
    forest = ForestGrid(4, 6, cell_size=5.0)
    xs = np.array([0.0, 4.99, 5.0, 29.9, -0.1, 30.0, 12.3])
    ys = np.array([0.0, 4.99, 5.0, 19.9, 3.0, 2.0, -7.5])

    rows, cols = forest.positions_to_cells(xs, ys)

    expected = [forest.position_to_cell(x, y) for x, y in zip(xs, ys, strict=True)]
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == expected
    np.testing.assert_array_equal(
        forest.in_bounds_mask(rows, cols),
        [forest.in_bounds(cell) for cell in expected],
    )


def test_positions_to_cells_rejects_non_finite():
    with pytest.raises(ValueError, match="finite"):
        ForestGrid(4, 4).positions_to_cells(np.array([1.0, np.nan]), np.array([1.0, 1.0]))


def test_occupancy_grid(ahorn_species_config):
    forest = ForestGrid(3, 4)
    assert not forest.occupancy_grid().any()

    for cell in ((0, 0), (2, 3)):
        x, y = forest.cell_center(cell)
        forest.add_tree(TreeAgent.from_height_class(ahorn_species_config, 1, x=x, y=y))

    occupied = forest.occupancy_grid()
    assert occupied.shape == (3, 4)
    assert set(zip(*np.nonzero(occupied), strict=True)) == {(0, 0), (2, 3)}



@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("rows", "cols", "fill"), [(1, 1, 1.0), (1, 6, 0.5), (7, 5, 0.3), (12, 12, 0.8)])
def test_shade_grid_matches_calculate_shade(tree_species_config, seed, rows, cols, fill):
    """Whole-grid shade equals the per-cell reference everywhere, incl. seedlings (k = 0) and edges."""
    rng = np.random.default_rng(seed)
    forest = ForestGrid(rows, cols)
    configs = list(tree_species_config.values())

    for index in rng.choice(rows * cols, size=round(fill * rows * cols), replace=False):
        cell = divmod(int(index), cols)
        config = configs[int(rng.integers(len(configs)))]
        x, y = forest.cell_center(cell)
        height_class = int(rng.integers(0, config.maximal_height_class + 1))
        forest.add_tree(TreeAgent.from_height_class(config, height_class, x=x, y=y))

    shade = forest.shade_grid()

    assert shade.shape == (rows, cols)
    for row in range(rows):
        for col in range(cols):
            assert shade[row, col] == forest.calculate_shade((row, col))


def test_height_grid_and_tree_cells(ahorn_species_config):
    forest = ForestGrid(2, 3)
    for cell, height_class in (((0, 1), 0), ((1, 2), 4)):
        x, y = forest.cell_center(cell)
        forest.add_tree(TreeAgent.from_height_class(ahorn_species_config, height_class, x=x, y=y))

    np.testing.assert_array_equal(forest.height_grid(), [[-1, 0, -1], [-1, -1, 4]])
    assert [cell for cell, _ in forest.tree_cells()] == [(0, 1), (1, 2)]
    assert [tree for _, tree in forest.tree_cells()] == list(forest.trees())


def test_snapshot_copies_trees(ahorn_species_config):
    forest = ForestGrid(2, 2)
    forest.add_tree(TreeAgent.from_height_class(ahorn_species_config, 2, x=7.5, y=2.5))

    snapshot = forest.snapshot(year=3)

    assert snapshot.year == 3
    assert snapshot.species_counts == {"Ahorn": 1}
    (tree,) = snapshot.trees
    age = 2 * ahorn_species_config.years_per_height_class
    assert (tree.height_class, tree.age, tree.x, tree.y) == (2, age, 7.5, 2.5)
