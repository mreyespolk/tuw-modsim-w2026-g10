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
