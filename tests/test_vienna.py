import pandas as pd
import pytest

from tree_propagation.species_config import load_species_configs_from_csv
from tree_propagation.vienna import forest_from_register, load_district_names, load_vienna_trees, select_districts


@pytest.fixture(scope="module")
def configs():
    return load_species_configs_from_csv("data/tree_species_config.csv")


def register(rows: list[tuple[int, float, float, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["district", "x_m", "y_m", "species", "height_class"])


def test_load_filters_districts(tmp_path):
    path = tmp_path / "trees.csv"
    trees = register([(4, 1.0, 2.0, "Ahorn", 2), (20, 3.0, 4.0, "Linde", 3), (5, 0.0, 0.0, "Buche", 1)])
    trees.to_csv(path, index=False)

    assert len(load_vienna_trees(path)) == 3
    assert load_vienna_trees(path, 20)["species"].tolist() == ["Linde"]
    assert sorted(load_vienna_trees(path, [4, 5])["district"]) == [4, 5]


def test_grid_is_shifted_to_trees_and_keeps_exact_positions(configs):
    result = forest_from_register(register([(1, 103.0, 52.0, "Ahorn", 2), (1, 117.5, 61.0, "Linde", 3)]), configs)

    assert result.origin == (100.0, 50.0)
    assert (result.forest.rows, result.forest.cols) == (3, 4)
    assert result.extent == (100.0, 120.0, 50.0, 65.0)
    positions = sorted((tree.x, tree.y) for tree in result.forest.trees())
    assert positions == [(3.0, 2.0), (17.5, 11.0)]


def test_age_follows_height_class(configs):
    tree = forest_from_register(register([(1, 0.0, 0.0, "Buche", 3)]), configs).forest.trees()[0]

    assert tree.height_class == 3
    assert tree.age == 3 * configs["Buche"].years_per_height_class


def test_collision_keeps_tallest_then_first(configs):
    trees = register([
        (1, 1.0, 1.0, "Ahorn", 2),
        (1, 2.0, 2.0, "Linde", 4),   # same cell, taller: kept
        (1, 6.0, 1.0, "Esche", 3),   # next cell: first of a tie, kept
        (1, 7.0, 2.0, "Pappel", 3),
    ])

    result = forest_from_register(trees, configs)

    assert result.trees_read == 4
    assert result.trees_dropped == 2
    assert sorted(t.species_config.species_name for t in result.forest.trees()) == ["Esche", "Linde"]


def test_unknown_species_rejected(configs):
    with pytest.raises(ValueError, match="Eiche"):
        forest_from_register(register([(1, 0.0, 0.0, "Eiche", 1)]), configs)


def test_select_districts_and_names(tmp_path):
    trees = register([(4, 1.0, 2.0, "Ahorn", 2), (20, 3.0, 4.0, "Linde", 3), (4, 0.0, 0.0, "Buche", 1)])
    names = tmp_path / "districts.csv"
    names.write_text("id,plz,name,gkz\n04,1040,Wieden,90401\n20,1200,Brigittenau,92001\n", encoding="utf-8")

    selected = select_districts(trees, 4)

    assert selected["species"].tolist() == ["Ahorn", "Buche"]
    assert selected.index.tolist() == [0, 1]
    assert load_district_names(names) == {4: "Wieden", 20: "Brigittenau"}


def test_summary(configs):
    result = forest_from_register(register([(1, 1.0, 1.0, "Ahorn", 2), (1, 2.0, 2.0, "Linde", 4)]), configs)

    summary = result.summary()

    assert summary["trees_read"] == 2
    assert summary["trees_dropped"] == 1
    assert summary["trees_placed"] == 1
    assert (summary["rows"], summary["cols"], summary["occupancy"]) == (1, 1, 1.0)
