"""Tests for the Matplotlib forest animation (tree_propagation.visualization.matplot)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tree_propagation.models import ForestSnapshot, TreeSnapshot  # noqa: E402
from tree_propagation.visualization import matplot as vmpl  # noqa: E402
from tree_propagation.visualization.common import SPECIES_COLORS  # noqa: E402

# Animations here are built and inspected but never saved.
pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _history(num_years: int) -> list[ForestSnapshot]:
    return [ForestSnapshot(year=y, trees=()) for y in range(num_years + 1)]


@pytest.mark.parametrize(("num_years", "year_step", "expected_frames"), [(10, 1, 11), (10, 4, 4), (3, 50, 2)])
def test_animate_forest_frame_count(num_years, year_step, expected_frames):
    animation = vmpl.animate_forest(_history(num_years), 10, 10, 5.0, ["Ahorn"], year_step=year_step)

    assert len(list(animation.new_frame_seq())) == expected_frames


def test_animate_forest_rejects_bad_input():
    with pytest.raises(ValueError, match="history"):
        vmpl.animate_forest([], 10, 10, 5.0, ["Ahorn"])
    with pytest.raises(ValueError, match="year_step"):
        vmpl.animate_forest(_history(2), 10, 10, 5.0, ["Ahorn"], year_step=0)


def test_frame_arrays_draw_taller_trees_last_and_size_by_height():
    snapshot = ForestSnapshot(
        year=0,
        trees=(
            TreeSnapshot("Pappel", 30, 5, 2.5, 2.5),
            TreeSnapshot("Buche", 0, 0, 7.5, 7.5),
            TreeSnapshot("Linde", 30, 2, 12.5, 12.5),
        ),
    )

    offsets, colors, sizes = vmpl._forest_frame_arrays(snapshot, size_by_height=True, cell_points=20.0)

    np.testing.assert_array_equal(offsets, [[7.5, 7.5], [12.5, 12.5], [2.5, 2.5]])
    assert colors == [SPECIES_COLORS["Buche"], SPECIES_COLORS["Linde"], SPECIES_COLORS["Pappel"]]
    assert sizes[0] < sizes[1] < sizes[2]

    _, _, fixed = vmpl._forest_frame_arrays(snapshot, size_by_height=False, cell_points=20.0)
    assert len(set(fixed.tolist())) == 1


# region Heatmap

from tree_propagation.visualization.common import (  # noqa: E402
    MIN_HEIGHT_SHADE,
    forest_heatmap_rgb,
    forest_snapshot_grids,
    hex_to_rgb,
)

SPECIES = ("Ahorn", "Buche")


def test_forest_snapshot_grids_maps_metres_to_cells():
    snapshot = ForestSnapshot(
        year=0,
        trees=(
            TreeSnapshot("Ahorn", 30, 2, 2.4, 0.1),    # row 0, col 0 (south-west corner)
            TreeSnapshot("Buche", 60, 5, 14.9, 7.6),   # row 1, col 2
            TreeSnapshot("Buche", 60, 5, 99.0, 99.0),  # outside a 2×3 grid: ignored
        ),
    )

    species, heights = forest_snapshot_grids(snapshot, rows=2, cols=3, cell_size=5.0, species_names=SPECIES)

    np.testing.assert_array_equal(species, [[0, -1, -1], [-1, -1, 1]])
    np.testing.assert_array_equal(heights, [[2, -1, -1], [-1, -1, 5]])


def test_forest_snapshot_grids_rejects_unknown_species():
    snapshot = ForestSnapshot(year=0, trees=(TreeSnapshot("Eiche", 1, 0, 1.0, 1.0),))

    with pytest.raises(ValueError, match="Eiche"):
        forest_snapshot_grids(snapshot, 2, 2, 5.0, SPECIES)


def test_forest_heatmap_rgb_lightens_shorter_trees():
    species = np.array([[0, 0, -1, 1]])
    heights = np.array([[0, 4, -1, 2]])
    ahorn, buche = (np.array(hex_to_rgb(SPECIES_COLORS[name])) for name in SPECIES)

    rgb = forest_heatmap_rgb(species, heights, SPECIES, max_height_classes=[4, 8])

    np.testing.assert_allclose(rgb[0, 0], 1 - (1 - ahorn) * MIN_HEIGHT_SHADE)          # k = 0: lightest
    np.testing.assert_allclose(rgb[0, 1], ahorn)                                       # k = K: full colour
    np.testing.assert_allclose(rgb[0, 2], [1.0, 1.0, 1.0])                             # empty: white
    np.testing.assert_allclose(rgb[0, 3], 1 - (1 - buche) * (MIN_HEIGHT_SHADE + (1 - MIN_HEIGHT_SHADE) * 2 / 8))

    flat = forest_heatmap_rgb(species, heights, SPECIES, max_height_classes=None)
    np.testing.assert_allclose(flat[0, 0], ahorn)                                      # no shading: full colour

    with pytest.raises(ValueError, match="one entry per species"):
        forest_heatmap_rgb(species, heights, SPECIES, max_height_classes=[4])


def test_animate_forest_heatmap_draws_south_at_bottom():
    history = [
        ForestSnapshot(year=0, trees=(TreeSnapshot("Ahorn", 60, 5, 2.5, 2.5),)),
        ForestSnapshot(year=1, trees=()),
    ]

    animation = vmpl.animate_forest_heatmap(history, 2, 3, 5.0, SPECIES, max_height_classes=[5, 6])

    image = plt.gcf().axes[0].images[0]
    assert image.origin == "lower"
    assert tuple(image.get_extent()) == (0, 15.0, 0, 10.0)
    np.testing.assert_allclose(image.get_array()[0, 0], hex_to_rgb(SPECIES_COLORS["Ahorn"]))
    assert len(list(animation.new_frame_seq())) == 2

# endregion


# region Species share panel

from tree_propagation.visualization.common import species_share_series  # noqa: E402


def test_species_share_series_percent_of_population():
    history = [
        ForestSnapshot(year=0, trees=(TreeSnapshot("Ahorn", 1, 0, 1, 1), TreeSnapshot("Buche", 1, 0, 6, 1),
                                      TreeSnapshot("Buche", 1, 0, 11, 1), TreeSnapshot("Buche", 1, 0, 16, 1))),
        ForestSnapshot(year=1, trees=()),
        ForestSnapshot(year=2, trees=(TreeSnapshot("Buche", 2, 0, 6, 1),)),
    ]

    years, shares = species_share_series(history, SPECIES)

    np.testing.assert_array_equal(years, [0, 1, 2])
    np.testing.assert_allclose(shares, [[25, 0, 0], [75, 0, 100]])   # empty year: all zero


@pytest.mark.parametrize("animate", [vmpl.animate_forest_heatmap, vmpl.animate_forest])
def test_share_panel_is_revealed_up_to_the_current_year(animate):
    history = [ForestSnapshot(year=y, trees=(TreeSnapshot("Ahorn", 30, 2, 2.5, 2.5),)) for y in range(11)]

    animation = animate(history, 2, 2, 5.0, SPECIES, year_step=5, show_species_shares=True)

    fig = plt.gcf()
    map_ax, share_ax = fig.axes
    assert share_ax.get_xlim() == (0.0, 10.0)
    assert share_ax.get_legend() is not None and map_ax.get_legend() is None

    cover = next(p for p in share_ax.patches if p.get_facecolor()[:3] == (1.0, 1.0, 1.0))
    animation._func(1)                         # second frame: year 5
    assert (cover.get_x(), cover.get_width()) == (5, 5)
    animation._func(2)                         # last frame: year 10, nothing hidden
    assert cover.get_width() == 0


def test_no_share_panel_by_default():
    vmpl.animate_forest_heatmap([ForestSnapshot(year=0, trees=())], 2, 2, 5.0, SPECIES)

    assert len(plt.gcf().axes) == 1

# endregion


# region Static forest maps

def test_plot_forest_map_is_shifted_by_origin():
    snapshot = ForestSnapshot(year=0, trees=(TreeSnapshot("Ahorn", 60, 5, 2.5, 2.5),))

    ax = vmpl.plot_forest_map(snapshot, 2, 3, 5.0, SPECIES, origin=(100.0, 50.0))

    image = ax.images[0]
    assert image.origin == "lower"
    assert tuple(image.get_extent()) == (100.0, 115.0, 50.0, 60.0)
    np.testing.assert_allclose(image.get_array()[0, 0], hex_to_rgb(SPECIES_COLORS["Ahorn"]))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == list(SPECIES)


def test_plot_forest_points_shifts_and_colours_trees():
    snapshot = ForestSnapshot(year=0, trees=(TreeSnapshot("Ahorn", 60, 5, 1.0, 2.0),))

    ax = vmpl.plot_forest_points(snapshot, origin=(10.0, 20.0))

    points = ax.collections[0]
    np.testing.assert_allclose(points.get_offsets(), [[11.0, 22.0]])
    np.testing.assert_allclose(points.get_facecolors()[0, :3], hex_to_rgb(SPECIES_COLORS["Ahorn"]))
    assert ax.get_legend() is None

# endregion
