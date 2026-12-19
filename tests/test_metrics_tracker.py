import numpy as np
import pytest

from tree_propagation.metrics_tracker import (
    EMPTY_LABEL,
    TIE_LABEL,
    MonteCarloMetricsTracker,
    RunMetricsTracker,
    wilson_interval,
)
from tree_propagation.models import ForestSnapshot, TreeSnapshot

SPECIES = ("Ahorn", "Buche", "Pappel")
CAPACITY = 100


def snapshot(year: int, **counts: int) -> ForestSnapshot:
    trees = tuple(
        TreeSnapshot(species=name, age=1, height_class=0, x=0.0, y=0.0)
        for name, count in counts.items()
        for _ in range(count)
    )
    return ForestSnapshot(year=year, trees=trees)


def run(*snapshots: ForestSnapshot) -> RunMetricsTracker:
    return RunMetricsTracker.from_history(snapshots, SPECIES, CAPACITY)


@pytest.fixture
def monte_carlo() -> MonteCarloMetricsTracker:
    """Four runs over years 0 and 1: Pappel leads early, at year 1 Ahorn wins twice, plus a tie and an empty forest."""
    mc = MonteCarloMetricsTracker(SPECIES, CAPACITY)
    mc.add_run(run(snapshot(0, Pappel=3), snapshot(1, Ahorn=5, Pappel=2)), seed=10)
    mc.add_run(run(snapshot(0, Pappel=4, Buche=1), snapshot(1, Ahorn=3, Buche=1)), seed=11)
    mc.add_run(run(snapshot(0, Pappel=2), snapshot(1, Ahorn=2, Buche=2)), seed=12)
    mc.add_run(run(snapshot(0, Pappel=1), snapshot(1)), seed=13)
    return mc


def test_wilson_interval_known_values():
    np.testing.assert_allclose(wilson_interval(5, 10), (0.2366, 0.7634), atol=1e-4)
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    assert wilson_interval(10, 10)[1] == 1.0


def test_wilson_interval_narrows_with_more_trials():
    low_small, high_small = wilson_interval(5, 10)
    low_large, high_large = wilson_interval(50, 100)
    assert high_large - low_large < high_small - low_small


@pytest.mark.parametrize(
    ("successes", "trials", "confidence"),
    [(1, 0, 0.95), (-1, 10, 0.95), (11, 10, 0.95), (5, 10, 1.0)],
)
def test_wilson_interval_rejects_invalid_arguments(successes, trials, confidence):
    with pytest.raises(ValueError):
        wilson_interval(successes, trials, confidence)


def test_winners_labels_ties_and_empty_forests(monte_carlo: MonteCarloMetricsTracker):
    assert monte_carlo.winners(0).tolist() == ["Pappel"] * 4

    winners = monte_carlo.winners(1)
    assert winners.tolist() == ["Ahorn", "Ahorn", TIE_LABEL, EMPTY_LABEL]
    assert winners.index.tolist() == [10, 11, 12, 13]


def test_winners_rejects_unrecorded_year(monte_carlo: MonteCarloMetricsTracker):
    with pytest.raises(KeyError):
        monte_carlo.winners(5)


def test_win_probabilities(monte_carlo: MonteCarloMetricsTracker):
    table = monte_carlo.win_probabilities(1)

    assert table.index.tolist() == list(SPECIES)
    assert table["wins"].tolist() == [2, 0, 0]
    assert (table["runs"] == 4).all()
    assert table.loc["Ahorn", "probability"] == 0.5
    # the tie and the empty forest are nobody's win
    assert table["probability"].sum() == 0.5
    assert (table["ci_low"] <= table["probability"]).all()
    assert (table["probability"] <= table["ci_high"]).all()
    np.testing.assert_allclose(
        table.loc["Ahorn", ["ci_low", "ci_high"]].to_numpy(float), wilson_interval(2, 4)
    )
