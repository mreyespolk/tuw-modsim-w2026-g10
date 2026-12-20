import pickle
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tree_propagation.agent import TreeAgent
from tree_propagation.environment import DEFAULT_ENVIRONMENT_STATE, EnvironmentState
from tree_propagation.establishment import Seed, SeedBatch
from tree_propagation.forest import ForestGrid
from tree_propagation.simulation import (
    ForestSimulation,
    ForestSimulationParams,
    RandomForestFactory,
    run_monte_carlo,
    run_monte_carlo_sweep,
    run_single,
)
from tree_propagation.species_config import SpeciesConfig


def test_initial_snapshot(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    forest.add_tree(
        TreeAgent.from_age(
            ahorn_species_config,
            age=30,
            x=2,
            y=2,
        )
    )

    simulation = ForestSimulation(
        forest,
        ForestSimulationParams(num_years=10),
    )

    assert simulation.current_year == 0
    assert len(simulation.history) == 1
    assert simulation.history[0].year == 0
    assert simulation.history[0].population == 1
    assert simulation.history[0].trees[0].age == 30

def test_empty_forest():
    simulation = ForestSimulation(
        forest=ForestGrid(10, 10),
        params=ForestSimulationParams(num_years=10),
    )

    history = simulation.run()

    assert simulation.current_year == 10
    assert len(history) == 11
    assert len(simulation.statistics) == 10

    assert all(
        snapshot.population == 0
        for snapshot in history
    )

def test_growth_and_snapshot_independence(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    tree = TreeAgent.newborn(
        ahorn_species_config,
        x=2,
        y=2,
    )

    forest.add_tree(tree)

    rng = Mock()
    rng.random.return_value = 0.99

    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(num_years=5),
        rng=rng,
    )

    history = simulation.run()

    assert tree.age == 5

    assert [
        snapshot.trees[0].age
        for snapshot in history
    ] == [0, 1, 2, 3, 4, 5]

def test_mortality_removes_trees(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    forest.add_tree(
        TreeAgent.newborn(
            ahorn_species_config,
            x=2,
            y=2,
        )
    )

    rng = Mock()
    rng.random.return_value = 0.0

    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(num_years=1),
        rng=rng,
    )

    statistics = simulation.step()

    assert statistics.deaths == 1
    assert statistics.population == 0

    assert len(forest) == 0
    assert not forest.is_occupied((0, 0))

def test_newborn_growth(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    rng = Mock()
    rng.random.side_effect = [0.0, 0.99]
    rng.integers.return_value = 0

    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(
            num_years=1,
            environment_state=EnvironmentState(
                establishment_probability=1.0,
            ),
        ),
        rng=rng,
    )

    seeds = SeedBatch.from_seeds([
        Seed(ahorn_species_config, x=2, y=2)
    ])

    with patch.object(
        simulation,
        "_produce_and_disperse_seeds",
        return_value=seeds,
    ):
        statistics = simulation.step()

    assert statistics.births == 1
    assert statistics.deaths == 0

    tree = forest.get_tree((0, 0))

    assert tree is not None
    assert tree.age == 1
    assert tree.height_class == 0

def test_mortality_is_simultaneous(
    ahorn_species_config: SpeciesConfig,
):
    forest = ForestGrid(10, 10)

    tall_tree = TreeAgent.from_height_class(
        ahorn_species_config,
        height_class=4,
        x=2,
        y=2,
    )

    small_tree = TreeAgent.newborn(
        ahorn_species_config,
        x=7,
        y=2,
    )

    forest.add_tree(tall_tree)
    forest.add_tree(small_tree)

    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(num_years=1),
    )

    with patch.object(
        TreeAgent,
        "die",
        autospec=True,
        side_effect=[True, False],
    ) as mock_die:

        deaths = simulation._apply_mortality()

    assert deaths == 1

    assert mock_die.call_args_list[0].kwargs["shade"] == 0
    assert mock_die.call_args_list[1].kwargs["shade"] == 1 / 8

    assert len(forest) == 1

def test_population_conservation(
    ahorn_species_config: SpeciesConfig,
):
    rng = np.random.default_rng(42)

    forest = ForestGrid.random(
        rows=10,
        cols=10,
        num_trees=10,
        configs={"Ahorn": ahorn_species_config},
        rng=rng,
    )

    simulation = ForestSimulation(
        forest=forest,
        params=ForestSimulationParams(num_years=20),
        rng=rng,
    )

    simulation.run()

    previous_population = 10

    for statistics in simulation.statistics:
        assert statistics.population == (
            previous_population
            + statistics.births
            - statistics.deaths
        )

        assert 0 <= statistics.population <= 100

        previous_population = statistics.population

def test_simulation_reproducibility(
    ahorn_species_config: SpeciesConfig,
):
    def run(seed: int):
        rng = np.random.default_rng(seed)

        forest = ForestGrid.random(
            rows=10,
            cols=10,
            num_trees=10,
            configs={"Ahorn": ahorn_species_config},
            rng=rng,
        )

        simulation = ForestSimulation(
            forest=forest,
            params=ForestSimulationParams(num_years=20),
            rng=rng,
        )

        return simulation.run()

    assert run(42) == run(42)

def test_step_counts_seeds_landing_outside_the_grid(
    tree_species_config: dict[str, SpeciesConfig],
):
    ahorn, buche = tree_species_config["Ahorn"], tree_species_config["Buche"]
    simulation = ForestSimulation(
        forest=ForestGrid(10, 10),  # 50 m × 50 m
        params=ForestSimulationParams(num_years=1),
        rng=np.random.default_rng(0),
    )

    seeds = SeedBatch.from_seeds([
        Seed(ahorn, x=2, y=2),       # inside
        Seed(ahorn, x=-1, y=2),      # west of the grid
        Seed(buche, x=20, y=60),     # north of the grid
        Seed(buche, x=20, y=20),     # inside
    ])

    with patch.object(simulation, "_produce_and_disperse_seeds", return_value=seeds):
        statistics = simulation.step()

    assert statistics.seeds_produced == 4
    assert statistics.seeds_outside == 2
    assert statistics.seeds_produced_by_species == {"Ahorn": 2, "Buche": 2}
    assert statistics.seeds_outside_by_species == {"Ahorn": 1, "Buche": 1}


def test_step_without_seeds_counts_nothing_outside():
    simulation = ForestSimulation(
        forest=ForestGrid(10, 10),
        params=ForestSimulationParams(num_years=1),
    )

    statistics = simulation.step()

    assert statistics.seeds_outside == 0
    assert statistics.seeds_produced_by_species == {}
    assert statistics.seeds_outside_by_species == {}


# region Monte Carlo runner

MC_YEARS = 5


@pytest.fixture
def factory(tree_species_config: dict[str, SpeciesConfig]) -> RandomForestFactory:
    return RandomForestFactory(rows=10, cols=12, num_trees=20, configs=tree_species_config)


@pytest.fixture
def species_names(tree_species_config: dict[str, SpeciesConfig]) -> tuple[str, ...]:
    return tuple(tree_species_config)


def test_random_forest_factory_builds_forest_and_is_picklable(factory: RandomForestFactory):
    forest = factory(np.random.default_rng(0))

    assert (forest.rows, forest.cols) == (10, 12)
    assert len(forest) == 20
    assert pickle.loads(pickle.dumps(factory)) == factory


def test_run_single_matches_a_plain_simulation(factory: RandomForestFactory, species_names):
    tracker = run_single(factory, seed=3, num_years=MC_YEARS, species_names=species_names)

    rng = np.random.default_rng(3)
    simulation = ForestSimulation(
        forest=factory(rng),
        params=ForestSimulationParams(environment_state=DEFAULT_ENVIRONMENT_STATE, num_years=MC_YEARS, seed=3),
        rng=rng,
    )
    history = simulation.run()

    np.testing.assert_array_equal(tracker.years, np.arange(MC_YEARS + 1))
    assert tracker.capacity == 120
    expected = [[snapshot.species_counts.get(name, 0) for name in species_names] for snapshot in history]
    np.testing.assert_array_equal(tracker.species_counts, expected)

    # seed statistics of every step, year 0 (initial state) without seeds
    assert tracker.seeds_produced[0].sum() == 0
    assert tracker.seeds_produced[1:].sum(axis=1).tolist() == [s.seeds_produced for s in simulation.statistics]
    assert tracker.seeds_outside[1:].sum(axis=1).tolist() == [s.seeds_outside for s in simulation.statistics]


def test_run_monte_carlo_is_independent_of_worker_count(factory: RandomForestFactory, species_names):
    serial = run_monte_carlo(factory, seeds=[5, 6, 7], num_years=MC_YEARS, species_names=species_names)
    parallel = run_monte_carlo(factory, seeds=[5, 6, 7], num_years=MC_YEARS, species_names=species_names, workers=2)

    assert len(serial) == len(parallel) == 3
    assert serial.seeds == parallel.seeds == [5, 6, 7]
    for a, b in zip(serial.runs, parallel.runs, strict=True):
        np.testing.assert_array_equal(a.species_counts, b.species_counts)


def test_run_monte_carlo_validates_arguments(factory: RandomForestFactory, species_names):
    with pytest.raises(ValueError, match="seed"):
        run_monte_carlo(factory, seeds=[], num_years=MC_YEARS, species_names=species_names)
    with pytest.raises(ValueError, match="workers"):
        run_monte_carlo(factory, seeds=[1], num_years=MC_YEARS, species_names=species_names, workers=0)


def test_run_monte_carlo_sweep_matches_single_settings(factory: RandomForestFactory, species_names):
    environments = {
        ("calm", 0.0): EnvironmentState(wind_strength=2, shade_mortality=0.0),
        ("windy", 1.0): EnvironmentState(wind_strength=30, shade_mortality=1.0),
    }
    calls = []

    sweep = run_monte_carlo_sweep(
        factory, environments, seeds=[5, 6], num_years=MC_YEARS, species_names=species_names,
        workers=2, progress=lambda done, total: calls.append((done, total)),
    )

    assert list(sweep) == list(environments)
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    for key, environment in environments.items():
        single = run_monte_carlo(factory, [5, 6], MC_YEARS, species_names, environment)
        assert sweep[key].seeds == [5, 6]
        for a, b in zip(sweep[key].runs, single.runs, strict=True):
            np.testing.assert_array_equal(a.species_counts, b.species_counts)


def test_run_monte_carlo_sweep_validates_arguments(factory: RandomForestFactory, species_names):
    with pytest.raises(ValueError, match="setting"):
        run_monte_carlo_sweep(factory, {}, seeds=[1], num_years=MC_YEARS, species_names=species_names)


def test_run_single_records_edge_counts_at_chosen_years(factory: RandomForestFactory, species_names):
    tracker = run_single(factory, seed=3, num_years=MC_YEARS, species_names=species_names, edge_years=[0, MC_YEARS])

    assert sorted(tracker.edge_counts) == [0, MC_YEARS]
    final = tracker.edge_counts[MC_YEARS]
    assert final["cells"].sum() == tracker.capacity
    np.testing.assert_array_equal(final[list(species_names)].sum().to_numpy(), tracker.species_counts[-1])

    with pytest.raises(ValueError, match="edge_years"):
        run_single(factory, seed=3, num_years=MC_YEARS, species_names=species_names, edge_years=[MC_YEARS + 1])


def test_run_monte_carlo_passes_edge_years_to_workers(factory: RandomForestFactory, species_names):
    mc = run_monte_carlo(factory, [5, 6], MC_YEARS, species_names, workers=2, edge_years=[MC_YEARS])

    assert len(mc.edge_summary(MC_YEARS, band=2)) == 2 * len(species_names)
