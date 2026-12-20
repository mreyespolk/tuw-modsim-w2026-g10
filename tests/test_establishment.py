from unittest.mock import Mock

import numpy as np
import pytest

from tree_propagation.agent import TreeAgent
from tree_propagation.environment import EnvironmentState
from tree_propagation.establishment import (
    Seed,
    SeedBatch,
    establish_seeds,
    establishment_probability,
)
from tree_propagation.forest import ForestGrid
from tree_propagation.species_config import SpeciesConfig


def test_establishment_in_full_light(
    ahorn_species_config: SpeciesConfig,
):
    environment = EnvironmentState(
        establishment_probability=0.5
    )

    probability = establishment_probability(
        species_config=ahorn_species_config,
        shade=0.0,
        environment_state=environment,
    )

    assert probability == pytest.approx(0.5)

def test_establishment_in_full_shade(
    ahorn_species_config: SpeciesConfig,
):
    environment = EnvironmentState(
        establishment_probability=0.5
    )

    probability = establishment_probability(
        species_config=ahorn_species_config,
        shade=1.0,
        environment_state=environment,
    )

    expected = 0.5 * ahorn_species_config.shade_tolerance

    assert probability == pytest.approx(expected)

def test_successful_establishment(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    seed = Seed(
        species_config=ahorn_species_config,
        x=12.4,
        y=7.8,
    )

    newborns = establish_seeds(
        forest=forest,
        seeds=[seed],
        environment_state=EnvironmentState(
            establishment_probability=1.0
        ),
        rng=np.random.default_rng(42),
    )

    assert len(newborns) == 1
    assert len(forest) == 1

    tree = forest.get_tree((1, 2))

    assert tree is newborns[0]
    assert tree.age == 0
    assert tree.height_class == 0
    assert tree.x == 12.4
    assert tree.y == 7.8

def test_failed_establishment(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    seed = Seed(ahorn_species_config, x=2, y=2)

    newborns = establish_seeds(
        forest=forest,
        seeds=[seed],
        environment_state=EnvironmentState(
            establishment_probability=0.0
        ),
        rng=np.random.default_rng(42),
    )

    assert len(newborns) == 0
    assert len(forest) == 0

@pytest.mark.parametrize(
    ("x", "y"),
    [
        (-1, 2),
        (2, -1),
        (50, 2),
        (2, 50),
    ],
)
def test_seeds_outside_forest(
    ahorn_species_config: SpeciesConfig,
    x: float,
    y: float,
):
    forest = ForestGrid(10, 10)

    seed = Seed(ahorn_species_config, x=x, y=y)

    newborns = establish_seeds(
        forest=forest,
        seeds=[seed],
        environment_state=EnvironmentState(
            establishment_probability=1.0
        ),
        rng=np.random.default_rng(42),
    )

    assert len(newborns) == 0
    assert len(forest) == 0

def test_seed_on_occupied_cell(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    existing_tree = TreeAgent.newborn(
        ahorn_species_config,
        x=2,
        y=2,
    )

    forest.add_tree(existing_tree)

    seed = Seed(ahorn_species_config, x=3, y=3)

    newborns = establish_seeds(
        forest=forest,
        seeds=[seed],
        environment_state=EnvironmentState(
            establishment_probability=1.0
        ),
        rng=np.random.default_rng(42),
    )

    assert len(newborns) == 0
    assert len(forest) == 1
    assert forest.get_tree((0, 0)) is existing_tree

def test_seed_competition(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    seeds = [
        Seed(ahorn_species_config, x=1, y=1),
        Seed(ahorn_species_config, x=2, y=2),
        Seed(ahorn_species_config, x=3, y=3),
    ]

    rng = Mock()
    rng.random.return_value = 0.0
    rng.integers.return_value = 2

    newborns = establish_seeds(
        forest=forest,
        seeds=seeds,
        environment_state=EnvironmentState(
            establishment_probability=1.0
        ),
        rng=rng,
    )

    assert len(newborns) == 1
    assert len(forest) == 1

    assert newborns[0].x == 3
    assert newborns[0].y == 3

    # One batched draw for the 3 candidate seeds, one batched pick for the single contested cell.
    rng.random.assert_called_once_with(3)
    rng.integers.assert_called_once()
    np.testing.assert_array_equal(rng.integers.call_args.args[0], [3])

def test_establishment_in_multiple_cells(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    seeds = [
        Seed(ahorn_species_config, x=1, y=1),
        Seed(ahorn_species_config, x=2, y=2),
        Seed(ahorn_species_config, x=6, y=6),
        Seed(ahorn_species_config, x=12, y=12),
    ]

    newborns = establish_seeds(
        forest=forest,
        seeds=seeds,
        environment_state=EnvironmentState(
            establishment_probability=1.0
        ),
        rng=np.random.default_rng(42),
    )

    assert len(newborns) == 3
    assert len(forest) == 3

    assert forest.is_occupied((0, 0))
    assert forest.is_occupied((1, 1))
    assert forest.is_occupied((2, 2))


# region SeedBatch

def test_seed_batch_from_dispersals_concatenates_and_indexes_species(
    tree_species_config: dict[str, SpeciesConfig],
):
    ahorn, buche = tree_species_config["Ahorn"], tree_species_config["Buche"]

    batch = SeedBatch.from_dispersals([
        (ahorn, np.array([1.0, 2.0]), np.array([10.0, 20.0])),
        (buche, np.array([]), np.array([])),          # tree without seeds is skipped
        (buche, np.array([3.0]), np.array([30.0])),
        (ahorn, np.array([4.0]), np.array([40.0])),   # species already in the table is reused
    ])

    assert len(batch) == 4
    assert batch.species_configs == (ahorn, buche)
    np.testing.assert_array_equal(batch.species_idx, [0, 0, 1, 0])
    np.testing.assert_array_equal(batch.x, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(batch.y, [10.0, 20.0, 30.0, 40.0])
    assert batch[2] == Seed(buche, x=3.0, y=30.0)


def test_seed_batch_round_trips_individual_seeds(ahorn_species_config: SpeciesConfig):
    seeds = [Seed(ahorn_species_config, x=1.5, y=2.5), Seed(ahorn_species_config, x=-3.0, y=4.0)]

    assert list(SeedBatch.from_seeds(seeds)) == seeds


def test_empty_seed_batch():
    assert len(SeedBatch.empty()) == 0
    assert len(SeedBatch.from_dispersals([])) == 0
    assert list(SeedBatch.empty()) == []
    assert SeedBatch.empty().species_counts() == {}


def test_seed_batch_species_counts(tree_species_config: dict[str, SpeciesConfig]):
    ahorn, buche = tree_species_config["Ahorn"], tree_species_config["Buche"]
    batch = SeedBatch.from_dispersals([
        (ahorn, np.array([1.0, 2.0]), np.array([0.0, 0.0])),
        (buche, np.array([3.0]), np.array([0.0])),
    ])

    assert batch.species_counts() == {"Ahorn": 2, "Buche": 1}
    # species without a selected seed are omitted
    assert batch.species_counts(np.array([True, False, False])) == {"Ahorn": 1}


def test_seed_batch_rejects_mismatched_lengths(ahorn_species_config: SpeciesConfig):
    with pytest.raises(ValueError, match="same length"):
        SeedBatch(
            species_configs=(ahorn_species_config,),
            species_idx=np.array([0, 0]),
            x=np.array([1.0]),
            y=np.array([1.0, 2.0]),
        )


def test_seed_batch_rejects_out_of_range_species_index(ahorn_species_config: SpeciesConfig):
    with pytest.raises(ValueError, match="species_configs"):
        SeedBatch(
            species_configs=(ahorn_species_config,),
            species_idx=np.array([1]),
            x=np.array([1.0]),
            y=np.array([1.0]),
        )


def test_establish_seeds_accepts_seed_batch(ahorn_species_config: SpeciesConfig):
    forest = ForestGrid(10, 10)
    batch = SeedBatch.from_seeds([Seed(ahorn_species_config, x=2.4, y=7.8)])

    newborns = establish_seeds(
        forest=forest,
        seeds=batch,
        environment_state=EnvironmentState(establishment_probability=1.0),
        rng=np.random.default_rng(42),
    )

    assert len(newborns) == 1
    assert (newborns[0].x, newborns[0].y) == (2.4, 7.8)  # exact landing position, not cell centre
    assert forest.is_occupied((1, 0))


def test_seed_competition_winner_is_uniform(ahorn_species_config: SpeciesConfig):
    """Three seeds always establish in one cell; each should win about a third of the time."""
    xs = (1.0, 2.0, 3.0)
    seeds = SeedBatch.from_seeds([Seed(ahorn_species_config, x=x, y=1.0) for x in xs])
    environment = EnvironmentState(establishment_probability=1.0)
    rng = np.random.default_rng(0)
    trials = 3000

    wins = {x: 0 for x in xs}
    for _ in range(trials):
        (tree,) = establish_seeds(ForestGrid(10, 10), seeds, environment, rng)
        wins[tree.x] += 1

    for count in wins.values():
        assert count / trials == pytest.approx(1 / 3, abs=0.04)


def test_vectorised_probability_matches_scalar_formula(
    tree_species_config: dict[str, SpeciesConfig],
):
    """Per-seed establishment frequency under shade follows `establishment_probability`."""
    buche = tree_species_config["Buche"]
    forest = ForestGrid(3, 3)
    # Tall trees on 4 of the 8 neighbours of the centre cell (1, 1): S = 0.5.
    for row, col in ((0, 0), (0, 1), (0, 2), (1, 0)):
        x, y = forest.cell_center((row, col))
        forest.add_tree(TreeAgent.from_height_class(buche, height_class=3, x=x, y=y))

    environment = EnvironmentState(establishment_probability=0.8)
    expected = establishment_probability(buche, shade=0.5, environment_state=environment)
    centre = forest.cell_center((1, 1))
    rng = np.random.default_rng(1)
    trials = 4000

    established = 0
    for _ in range(trials):
        newborns = establish_seeds(
            forest, [Seed(buche, x=centre[0], y=centre[1])], environment, rng
        )
        if newborns:
            forest.remove_tree((1, 1))
        established += len(newborns)

    assert established / trials == pytest.approx(expected, abs=0.03)

# endregion
