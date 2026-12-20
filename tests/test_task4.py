import numpy as np
import pytest

from task4 import (
    BoundaryConfig,
    SweepConfig,
    load_boundary,
    load_sweep,
    run_boundary,
    run_sweep,
    save_boundary,
    save_sweep,
    sweep_counts_frame,
    sweep_tables,
)
from tree_propagation.species_config import SpeciesConfig


@pytest.fixture(scope="module")
def tiny_config(tree_species_config_module: dict[str, SpeciesConfig]) -> SweepConfig:
    return SweepConfig(
        wind_strengths=(2, 30),
        shade_mortalities=(0.0, 1.0),
        runs=2,
        years=4,
        rows=8,
        cols=8,
        coverage_pct=30.0,
        species=tuple(tree_species_config_module),
    )


@pytest.fixture(scope="module")
def tree_species_config_module(request) -> dict[str, SpeciesConfig]:
    from tree_propagation.species_config import load_species_configs_from_csv

    return load_species_configs_from_csv(request.config.rootpath / "data" / "tree_species_config.csv")


@pytest.fixture(scope="module")
def tiny_sweep(tiny_config, tree_species_config_module):
    return run_sweep(tiny_config, tree_species_config_module)


def test_run_sweep_covers_every_setting_and_seed(tiny_config, tiny_sweep):
    assert list(tiny_sweep) == [(2, 0.0), (2, 1.0), (30, 0.0), (30, 1.0)]
    for monte_carlo in tiny_sweep.values():
        assert monte_carlo.seeds == list(tiny_config.seeds)
        np.testing.assert_array_equal(monte_carlo.years, np.arange(tiny_config.years + 1))
        assert monte_carlo.capacity == 64


def test_counts_frame_is_one_row_per_run_and_year(tiny_config, tiny_sweep):
    frame = sweep_counts_frame(tiny_sweep)

    assert list(frame.columns[:4]) == ["wind_strength", "shade_mortality", "seed", "year"]
    assert list(frame.columns[4:]) == list(tiny_config.species)
    assert len(frame) == 4 * tiny_config.runs * (tiny_config.years + 1)


def test_save_and_load_round_trip(tmp_path, tiny_config, tiny_sweep):
    save_sweep(tiny_sweep, tiny_config, tmp_path)

    config, loaded = load_sweep(tmp_path)

    assert config == tiny_config
    assert list(loaded) == list(tiny_sweep)
    for key, monte_carlo in tiny_sweep.items():
        assert loaded[key].seeds == monte_carlo.seeds
        for a, b in zip(loaded[key].runs, monte_carlo.runs, strict=True):
            np.testing.assert_array_equal(a.years, b.years)
            np.testing.assert_array_equal(a.species_counts, b.species_counts)


def test_sweep_tables_per_report_year(tiny_config, tiny_sweep):
    tables = sweep_tables(tiny_sweep, report_years=[2, 4])

    wins = tables["win_probabilities"]
    assert wins.columns[0] == "year"
    assert sorted(wins["year"].unique()) == [2, 4]
    assert len(wins) == 2 * 4 * len(tiny_config.species)
    assert len(tables["most_likely_winners"]) == 2 * 4
    assert "significant" in tables["winner_changes"].columns


@pytest.mark.parametrize(
    "changes",
    [{"wind_strengths": ()}, {"runs": 0}, {"shade_mortalities": (1.5,)}, {"wind_strengths": (0,)}],
)
def test_sweep_config_validates(changes):
    with pytest.raises(ValueError):
        SweepConfig(**changes)


# region boundary experiment


@pytest.fixture(scope="module")
def boundary_config(tree_species_config_module) -> BoundaryConfig:
    return BoundaryConfig(
        grid_sizes=(8, 12),
        wind_strengths=(2, 30),
        runs=2,
        years=4,
        report_years=(2, 4),
        edge_band=2,
        coverage_pct=30.0,
        species=tuple(tree_species_config_module),
    )


@pytest.fixture(scope="module")
def boundary_results(boundary_config, tree_species_config_module):
    return run_boundary(boundary_config, tree_species_config_module)


def test_run_boundary_covers_grid_sizes_and_wind_strengths(boundary_config, boundary_results):
    assert list(boundary_results) == [8, 12]
    for size, sweep in boundary_results.items():
        assert list(sweep) == [(2, 0.3), (30, 0.3)]
        for monte_carlo in sweep.values():
            assert monte_carlo.capacity == size * size
            assert sorted(monte_carlo.runs[0].edge_counts) == [2, 4]


def test_save_and_load_boundary(tmp_path, boundary_config, boundary_results):
    tables = save_boundary(boundary_results, boundary_config, tmp_path)

    config, loaded = load_boundary(tmp_path)

    assert config == boundary_config
    assert set(loaded) == set(tables) == {
        "counts", "seed_loss", "edge_counts", "win_probabilities", "shares", "edge_summary",
    }
    assert (tmp_path / "counts.csv.gz").exists()
    for name, table in tables.items():
        assert len(loaded[name]) == len(table), name


def test_boundary_tables_shapes(boundary_config, boundary_results, tmp_path):
    tables = save_boundary(boundary_results, boundary_config, tmp_path)
    species = len(boundary_config.species)
    settings = 2 * 2  # grid sizes × wind strengths

    assert len(tables["seed_loss"]) == settings * boundary_config.runs * species
    assert len(tables["shares"]) == settings * 2 * species  # × report years
    assert len(tables["edge_summary"]) == settings * 2 * boundary_config.runs * species
    assert tables["edge_counts"].groupby(["grid_size", "wind_strength", "year", "seed"])["cells"].sum().isin(
        [64, 144]
    ).all()
    loss = tables["seed_loss"]
    assert (loss["seeds_outside"] <= loss["seeds_produced"]).all()


@pytest.mark.parametrize(
    "changes",
    [{"grid_sizes": ()}, {"report_years": (300,)}, {"edge_band": 0}, {"grid_sizes": (10,), "edge_band": 5}],
)
def test_boundary_config_validates(changes):
    with pytest.raises(ValueError):
        BoundaryConfig(**changes)
