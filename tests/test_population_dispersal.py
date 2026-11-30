"""Tests for the batched, population-level seed production and dispersal (simulation.produce_and_disperse_seeds).

The batched path must follow the same model as the per-tree `TreeAgent.produce_seeds` /
`TreeAgent.disperse_seeds`; only the order of random draws differs, so the checks are statistical.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from tree_propagation.agent import TreeAgent
from tree_propagation.environment import DEFAULT_ENVIRONMENT_STATE
from tree_propagation.simulation import produce_and_disperse_seeds
from tree_propagation.species_config import SpeciesConfig


def _tallest(config: SpeciesConfig, x: float = 0.0, y: float = 0.0) -> TreeAgent:
    """A mature tree at its maximal height class (age K·T ≥ A for every species in the CSV)."""
    tree = TreeAgent.from_height_class(config, config.maximal_height_class, x=x, y=y)
    assert tree.is_mature
    return tree


def test_no_trees_gives_empty_batch():
    batch = produce_and_disperse_seeds([], DEFAULT_ENVIRONMENT_STATE, np.random.default_rng(0))

    assert len(batch) == 0


def test_immature_and_seedling_trees_produce_nothing_and_draw_nothing(ahorn_species_config: SpeciesConfig):
    trees = [
        TreeAgent.newborn(ahorn_species_config),                                     # k = 0
        TreeAgent.from_age(ahorn_species_config, ahorn_species_config.maturity_age - 1),  # immature
    ]
    rng = Mock()

    batch = produce_and_disperse_seeds(trees, DEFAULT_ENVIRONMENT_STATE, rng)

    assert len(batch) == 0
    rng.poisson.assert_not_called()


def test_mean_seed_count_is_fecundity_times_height(ahorn_species_config: SpeciesConfig):
    trees = [_tallest(ahorn_species_config, x=float(i), y=0.0) for i in range(50)]
    rng = np.random.default_rng(1)
    years = 200

    total = sum(len(produce_and_disperse_seeds(trees, DEFAULT_ENVIRONMENT_STATE, rng)) for _ in range(years))

    expected = ahorn_species_config.fecundity * ahorn_species_config.maximal_height_class * len(trees) * years
    assert total == pytest.approx(expected, rel=0.02)


def test_seeds_leave_from_each_parents_exact_position(tree_species_config: dict[str, SpeciesConfig]):
    """Two parents of the same (species, k) group far apart: every seed lands near one of them."""
    config = tree_species_config["Akazie"]  # short fixed dispersal distance
    parents = [(0.0, 0.0), (1e6, -1e6)]
    trees = [_tallest(config, x=x, y=y) for x, y in parents]

    batch = produce_and_disperse_seeds(trees, DEFAULT_ENVIRONMENT_STATE, np.random.default_rng(2))

    distances = np.stack([np.hypot(batch.x - x, batch.y - y) for x, y in parents])
    nearest = distances.argmin(axis=0)
    assert len(batch) > 0
    assert set(nearest.tolist()) == {0, 1}                  # both parents dispersed seeds
    assert distances.min(axis=0).max() < 50 * config.mean_dispersal_distance
    assert distances.min(axis=0).mean() == pytest.approx(config.mean_dispersal_distance, rel=0.25)


def test_species_table_and_indices(tree_species_config: dict[str, SpeciesConfig]):
    ahorn, buche = tree_species_config["Ahorn"], tree_species_config["Buche"]
    trees = [_tallest(ahorn, x=0.0), _tallest(buche, x=1e6), _tallest(ahorn, x=10.0)]

    batch = produce_and_disperse_seeds(trees, DEFAULT_ENVIRONMENT_STATE, np.random.default_rng(3))

    assert batch.species_configs == (ahorn, buche)
    is_buche = batch.species_idx == 1
    assert is_buche.any() and (~is_buche).any()
    # Buche seeds come from the parent at x = 1e6, Ahorn seeds from the two near x = 0.
    assert (batch.x[is_buche] > 5e5).all()
    assert (batch.x[~is_buche] < 5e5).all()


@pytest.mark.parametrize("species", ["Ahorn", "Buche"])  # wind (wind rose) and animal (uniform)
def test_dispersal_matches_per_tree_path(tree_species_config: dict[str, SpeciesConfig], species: str):
    """Mean distance and mean displacement agree with the per-tree TreeAgent methods."""
    config = tree_species_config[species]
    trees = [_tallest(config) for _ in range(40)]
    env = DEFAULT_ENVIRONMENT_STATE
    r_bar = trees[0].mean_dispersal_distance(env)

    batched_rng = np.random.default_rng(4)
    batched = [produce_and_disperse_seeds(trees, env, batched_rng) for _ in range(60)]
    bx = np.concatenate([b.x for b in batched])
    by = np.concatenate([b.y for b in batched])

    per_tree_rng = np.random.default_rng(5)
    px, py = [], []
    for _ in range(60):
        for tree in trees:
            tree.produce_seeds(per_tree_rng)
            x, y, _ = tree.disperse_seeds(per_tree_rng, env)
            px.append(x)
            py.append(y)
    px, py = np.concatenate(px), np.concatenate(py)

    assert len(bx) == pytest.approx(len(px), rel=0.05)
    assert np.hypot(bx, by).mean() == pytest.approx(r_bar, rel=0.03)
    assert np.hypot(px, py).mean() == pytest.approx(r_bar, rel=0.03)
    # Mean displacement (net drift, ≈ 0 for uniform directions) agrees within a few % of r̄.
    assert bx.mean() == pytest.approx(px.mean(), abs=0.04 * r_bar)
    assert by.mean() == pytest.approx(py.mean(), abs=0.04 * r_bar)
