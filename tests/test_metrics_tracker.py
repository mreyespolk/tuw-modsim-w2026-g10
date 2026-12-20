import numpy as np
import pytest

from tree_propagation.forest import ForestGrid
from tree_propagation.metrics_tracker import (
    EMPTY_LABEL,
    TIE_LABEL,
    MonteCarloMetricsTracker,
    RunMetricsTracker,
    edge_distance_counts,
    edge_interior_summary,
    most_likely_winners,
    sweep_win_table,
    wilson_interval,
    winner_changes,
)
from tree_propagation.models import ForestSnapshot, ForestYearStatistics, TreeSnapshot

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


# region parameter sweeps

PARAMETERS = ("wind_strength", "shade_mortality")


def monte_carlo_with_winners(*winners: str) -> MonteCarloMetricsTracker:
    """One single-year run per entry, won by that species."""
    mc = MonteCarloMetricsTracker(SPECIES, CAPACITY)
    for seed, winner in enumerate(winners):
        mc.add_run(run(snapshot(0, **{winner: 2})), seed=seed)
    return mc


@pytest.fixture
def sweep() -> dict[tuple[float, float], MonteCarloMetricsTracker]:
    """
    16 runs per setting. At β = 0 the winner switches clearly from Ahorn (9/16) to Pappel (16/16)
    between s = 10 and 30; the other switches are 9/16 vs 7/16 and therefore random variation.
    """
    return {
        (2, 0.0): monte_carlo_with_winners(*["Ahorn"] * 16),
        (10, 0.0): monte_carlo_with_winners(*["Ahorn"] * 9, *["Pappel"] * 7),
        (30, 0.0): monte_carlo_with_winners(*["Pappel"] * 16),
        (2, 1.0): monte_carlo_with_winners(*["Ahorn"] * 9, *["Pappel"] * 7),
        (10, 1.0): monte_carlo_with_winners(*["Pappel"] * 9, *["Ahorn"] * 7),
        (30, 1.0): monte_carlo_with_winners(*["Pappel"] * 9, *["Ahorn"] * 7),
    }


def test_sweep_win_table(sweep):
    table = sweep_win_table(sweep, PARAMETERS, year=0)

    assert list(table.columns[:3]) == [*PARAMETERS, "species"]
    assert len(table) == len(sweep) * len(SPECIES)
    row = table.set_index([*PARAMETERS, "species"]).loc[(10, 0.0, "Ahorn")]
    assert (row["wins"], row["runs"]) == (9, 16)


def test_sweep_win_table_rejects_mismatched_points(sweep):
    with pytest.raises(ValueError, match="does not match"):
        sweep_win_table(sweep, ("wind_strength",), year=0)
    with pytest.raises(ValueError, match="no parameter settings"):
        sweep_win_table({}, PARAMETERS, year=0)


def test_most_likely_winners(sweep):
    winners = most_likely_winners(sweep_win_table(sweep, PARAMETERS, year=0), PARAMETERS)

    lookup = winners.set_index(list(PARAMETERS))["winner"]
    assert lookup[(2, 0.0)] == "Ahorn"
    assert lookup[(10, 0.0)] == "Ahorn"
    assert lookup[(30, 0.0)] == "Pappel"
    assert lookup[(10, 1.0)] == "Pappel"
    assert winners.set_index(list(PARAMETERS)).loc[(10, 0.0), "probability"] == 9 / 16


def test_most_likely_winners_labels_ties():
    table = sweep_win_table({(1,): monte_carlo_with_winners("Ahorn", "Pappel")}, ("s",), year=0)

    assert most_likely_winners(table, ("s",))["winner"].tolist() == [TIE_LABEL]


def test_winner_changes_finds_neighbouring_switches_and_flags_noise(sweep):
    changes = winner_changes(sweep_win_table(sweep, PARAMETERS, year=0), PARAMETERS)

    found = {
        (row["parameter"], row["from"], row["to"], row["winner_from"], row["winner_to"]): row["significant"]
        for row in changes.to_dict("records")
    }
    assert found == {
        ("wind_strength", 10, 30, "Ahorn", "Pappel"): True,   # Ahorn 9/16 → 0/16
        ("wind_strength", 2, 10, "Ahorn", "Pappel"): False,   # at β = 1: 9/16 vs 7/16
        ("shade_mortality", 0.0, 1.0, "Ahorn", "Pappel"): False,  # at s = 10
    }

    clear = changes[changes["significant"]].iloc[0]
    assert clear["shade_mortality"] == 0.0  # the fixed parameter of that pair
    assert (clear["winner_from_p_before"], clear["winner_from_p_after"]) == (9 / 16, 0.0)
    assert (clear["winner_to_p_before"], clear["winner_to_p_after"]) == (7 / 16, 1.0)


def test_winner_changes_empty_when_the_winner_never_changes():
    sweep = {(s,): monte_carlo_with_winners("Ahorn", "Ahorn") for s in (1, 2, 3)}

    changes = winner_changes(sweep_win_table(sweep, ("s",), year=0), ("s",))

    assert changes.empty
    assert "significant" in changes.columns


# region edge effects

# 5 × 6 grid of 5 m cells. Distance to the edge per row: 0 1 2 1 0, per column: 0 1 2 2 1 0,
# so 18 border cells (distance 0), 10 at distance 1 and 2 at distance 2.
EDGE_GRID = ForestGrid(5, 6, 5.0)


def tree_at(species: str, x: float, y: float) -> TreeSnapshot:
    return TreeSnapshot(species=species, age=1, height_class=0, x=x, y=y)


@pytest.fixture
def edge_snapshot() -> ForestSnapshot:
    return ForestSnapshot(year=0, trees=(
        tree_at("Ahorn", 2, 2),     # cell (0, 0), distance 0
        tree_at("Pappel", 27, 22),  # cell (4, 5), distance 0
        tree_at("Pappel", 7, 7),    # cell (1, 1), distance 1
        tree_at("Ahorn", 12, 12),   # cell (2, 2), distance 2
    ))


def test_edge_distance_counts(edge_snapshot):
    counts = edge_distance_counts(edge_snapshot, EDGE_GRID, SPECIES)

    assert counts.index.tolist() == [0, 1, 2]
    assert counts["cells"].tolist() == [18, 10, 2]
    assert counts["Ahorn"].tolist() == [1, 0, 1]
    assert counts["Pappel"].tolist() == [1, 1, 0]
    assert counts["Buche"].tolist() == [0, 0, 0]


def test_edge_distance_counts_rejects_trees_outside_and_unknown_species():
    with pytest.raises(ValueError, match="outside"):
        edge_distance_counts(ForestSnapshot(0, (tree_at("Ahorn", -1, 2),)), EDGE_GRID, SPECIES)
    with pytest.raises(ValueError, match="Unknown species"):
        edge_distance_counts(ForestSnapshot(0, (tree_at("Linde", 2, 2),)), EDGE_GRID, SPECIES)


def test_edge_interior_summary(edge_snapshot):
    counts = edge_distance_counts(edge_snapshot, EDGE_GRID, SPECIES)

    one = edge_interior_summary(counts, band=1)  # edge: 18 cells, interior: 12 cells
    assert one.index.tolist() == list(SPECIES)
    assert one.loc["Ahorn", "edge_cover"] == pytest.approx(1 / 18)
    assert one.loc["Ahorn", "interior_cover"] == pytest.approx(1 / 12)
    assert one.loc["Pappel", "edge_share"] == 0.5
    assert one.loc["Buche", "interior_share"] == 0.0

    two = edge_interior_summary(counts, band=2)  # edge: 28 cells, interior: the 2 central cells
    assert two.loc["Pappel", "edge_share"] == pytest.approx(2 / 3)
    assert two.loc["Ahorn", "interior_share"] == 1.0
    assert two.loc["Ahorn", "interior_cover"] == 0.5


@pytest.mark.parametrize("band", [0, 3])
def test_edge_interior_summary_needs_both_zones(edge_snapshot, band):
    counts = edge_distance_counts(edge_snapshot, EDGE_GRID, SPECIES)

    with pytest.raises(ValueError, match="band"):
        edge_interior_summary(counts, band)


def test_edge_interior_summary_of_empty_forest():
    counts = edge_distance_counts(ForestSnapshot(0, ()), EDGE_GRID, SPECIES)
    summary = edge_interior_summary(counts, band=1)

    assert (summary[["edge_cover", "interior_cover"]] == 0).all().all()
    assert summary[["edge_share", "interior_share"]].isna().all().all()


# region from_counts


def test_run_tracker_from_counts_round_trips():
    original = run(snapshot(0, Pappel=3), snapshot(5, Ahorn=5, Pappel=2))

    rebuilt = RunMetricsTracker.from_counts(SPECIES, CAPACITY, original.years, original.species_counts)

    np.testing.assert_array_equal(rebuilt.years, [0, 5])
    np.testing.assert_array_equal(rebuilt.species_counts, original.species_counts)
    assert rebuilt.at(5) == original.at(5)


@pytest.mark.parametrize(
    ("years", "counts", "message"),
    [
        ([0, 1], [[1, 0, 0]], "shape"),
        ([0], [[-1, 0, 0]], "non-negative"),
        ([0], [[0.5, 0, 0]], "non-negative"),
        ([1, 1], [[0, 0, 0], [0, 0, 0]], "increasing"),
        ([0], [[CAPACITY, 1, 0]], "more trees"),
    ],
)
def test_run_tracker_from_counts_validates(years, counts, message):
    with pytest.raises(ValueError, match=message):
        RunMetricsTracker.from_counts(SPECIES, CAPACITY, years, np.array(counts))


# region seed loss


def statistics(year: int, produced: dict[str, int], outside: dict[str, int]) -> ForestYearStatistics:
    return ForestYearStatistics(
        year=year, seeds_produced=sum(produced.values()), births=0, deaths=0, population=0,
        seeds_outside=sum(outside.values()), seeds_produced_by_species=produced, seeds_outside_by_species=outside,
    )


def test_run_tracker_records_seed_statistics():
    tracker = RunMetricsTracker(SPECIES, CAPACITY)
    tracker.record(snapshot(0, Ahorn=1))  # initial state: no seeds
    tracker.record(snapshot(1, Ahorn=1), statistics(1, {"Ahorn": 10, "Pappel": 4}, {"Pappel": 3}))

    np.testing.assert_array_equal(tracker.seeds_produced, [[0, 0, 0], [10, 0, 4]])
    np.testing.assert_array_equal(tracker.seeds_outside, [[0, 0, 0], [0, 0, 3]])


def test_run_tracker_rejects_mismatched_statistics():
    tracker = RunMetricsTracker(SPECIES, CAPACITY)
    with pytest.raises(ValueError, match="same year"):
        tracker.record(snapshot(1), statistics(2, {}, {}))
    with pytest.raises(ValueError, match="Unknown species"):
        tracker.record(snapshot(1), statistics(1, {"Linde": 1}, {}))


def test_from_counts_has_no_seed_statistics():
    tracker = RunMetricsTracker.from_counts(SPECIES, CAPACITY, [0, 1], np.zeros((2, 3), dtype=int))

    np.testing.assert_array_equal(tracker.seeds_produced, np.zeros((2, 3)))


def test_seed_loss_frame_sums_over_years():
    mc = MonteCarloMetricsTracker(SPECIES, CAPACITY)
    for seed, lost in ((7, 1), (8, 2)):
        tracker = RunMetricsTracker(SPECIES, CAPACITY)
        tracker.record(snapshot(0))
        tracker.record(snapshot(1), statistics(1, {"Ahorn": 4}, {"Ahorn": lost}))
        tracker.record(snapshot(2), statistics(2, {"Ahorn": 4}, {}))
        mc.add_run(tracker, seed=seed)

    frame = mc.seed_loss_frame().set_index(["seed", "species"])

    assert len(frame) == 2 * len(SPECIES)
    assert frame.loc[(7, "Ahorn"), "seeds_produced"] == 8
    assert frame.loc[(8, "Ahorn"), "share_outside"] == 2 / 8
    assert np.isnan(frame.loc[(7, "Buche"), "share_outside"])  # no seeds produced


# region edge counts per run


def test_run_tracker_records_edge_counts(edge_snapshot):
    tracker = RunMetricsTracker(SPECIES, 30)
    tracker.record(edge_snapshot)
    counts = edge_distance_counts(edge_snapshot, EDGE_GRID, SPECIES)

    tracker.record_edge_counts(0, counts)

    assert list(tracker.edge_counts) == [0]
    assert tracker.edge_counts[0].equals(counts)
    with pytest.raises(ValueError, match="not been recorded"):
        tracker.record_edge_counts(5, counts)
    with pytest.raises(ValueError, match="cells"):
        tracker.record_edge_counts(0, counts.drop(columns="cells"))


def test_monte_carlo_edge_summary(edge_snapshot):
    mc = MonteCarloMetricsTracker(SPECIES, 30)
    for seed in (3, 4):
        tracker = RunMetricsTracker(SPECIES, 30)
        tracker.record(edge_snapshot)
        tracker.record_edge_counts(0, edge_distance_counts(edge_snapshot, EDGE_GRID, SPECIES))
        mc.add_run(tracker, seed=seed)

    summary = mc.edge_summary(0, band=1)

    assert len(summary) == 2 * len(SPECIES)
    assert list(summary.columns[:3]) == ["run", "seed", "species"]
    row = summary.set_index(["seed", "species"]).loc[(4, "Pappel")]
    assert row["edge_share"] == 0.5
    with pytest.raises(KeyError, match="no edge counts"):
        mc.edge_summary(1, band=1)
