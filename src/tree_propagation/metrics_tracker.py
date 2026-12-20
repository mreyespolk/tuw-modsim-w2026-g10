"""

Per-year forest metrics for one run, and their aggregation over Monte Carlo runs.

"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from tree_propagation.forest import ForestGrid
from tree_propagation.models import ForestSnapshot, ForestYearStatistics

DEFAULT_QUANTILES = (0.05, 0.5, 0.95)
DEFAULT_CONFIDENCE = 0.95
TIE_LABEL = "tie"  # winner label when several species share the largest count
EMPTY_LABEL = "none"  # winner label for an empty forest


def wilson_interval(successes: int, trials: int, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """
    Wilson score confidence interval for a binomial proportion `successes / trials`.

    Unlike the normal approximation it stays inside [0, 1] and is reliable for few trials and
    proportions near 0 or 1.
    """

    if trials <= 0:
        raise ValueError("trials must be positive.")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")

    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half_width = z / denominator * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
    # the bounds are exactly 0 / 1 at the extremes; pin them against floating-point round-off
    low = 0.0 if successes == 0 else max(0.0, centre - half_width)
    high = 1.0 if successes == trials else min(1.0, centre + half_width)
    return float(low), float(high)


@dataclass(frozen=True)
class SnapshotMetrics:
    """
    
    Metrics of the forest at one point in time.
    
    """

    year: int
    population: int
    occupancy: float  # share of grid cells holding a tree, in [0, 1]
    species_counts: dict[str, int]
    species_shares: dict[str, float]  # share of the population; NaN if the forest is empty
    species_cover: dict[str, float]  # share of grid cells held by the species, in [0, 1]


def compute_snapshot_metrics(
    snapshot: ForestSnapshot,
    capacity: int,
    species_names: Sequence[str],
) -> SnapshotMetrics:
    """
    
    Metrics of one snapshot; `capacity` is the number of grid cells (rows * cols).
    
    """

    if capacity <= 0:
        raise ValueError("Capacity must be positive.")

    raw_counts = snapshot.species_counts
    counts = {name: raw_counts.get(name, 0) for name in species_names}
    population = snapshot.population

    return SnapshotMetrics(
        year=snapshot.year,
        population=population,
        occupancy=population / capacity,
        species_counts=counts,
        species_shares={
            name: (count / population if population else float("nan"))
            for name, count in counts.items()
        },
        species_cover={name: count / capacity for name, count in counts.items()},
    )


class RunMetricsTracker:
    """
    
    Metrics of a single simulation run: one snapshot per year.
    
    """

    def __init__(self, species_names: Sequence[str], capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be positive.")

        self.species_names = tuple(species_names)
        self.capacity = capacity
        self._years: list[int] = []
        self._counts: list[list[int]] = []
        self._seeds_produced: list[list[int]] = []  # per year and species; zero where no statistics
        self._seeds_outside: list[list[int]] = []
        self._edge_counts: dict[int, pd.DataFrame] = {}  # year → `edge_distance_counts`, where recorded

    @classmethod
    def from_history(
        cls,
        history: Iterable[ForestSnapshot],
        species_names: Sequence[str],
        capacity: int,
    ) -> "RunMetricsTracker":
        tracker = cls(species_names, capacity)
        for snapshot in history:
            tracker.record(snapshot)
        return tracker

    @classmethod
    def from_counts(
        cls,
        species_names: Sequence[str],
        capacity: int,
        years: Sequence[int],
        counts: np.ndarray,
    ) -> "RunMetricsTracker":
        """
        Rebuild a tracker from stored data: `counts` has shape (len(years), len(species_names)), in
        the order of `species_names`. Inverse of reading `years` and `species_counts`.
        """

        counts = np.asarray(counts)
        years = [int(year) for year in years]
        if counts.shape != (len(years), len(species_names)):
            raise ValueError(f"counts must have shape ({len(years)}, {len(species_names)}), not {counts.shape}.")
        if np.any(counts < 0) or not np.array_equal(counts, np.round(counts)):
            raise ValueError("counts must be non-negative integers.")
        if any(later <= earlier for earlier, later in zip(years, years[1:], strict=False)):
            raise ValueError("years must be strictly increasing.")
        if np.any(counts.sum(axis=1) > capacity):
            raise ValueError("A year has more trees than the grid has cells.")

        tracker = cls(species_names, capacity)
        tracker._years = years
        tracker._counts = counts.astype(np.int64).tolist()
        tracker._seeds_produced = [[0] * len(species_names) for _ in years]
        tracker._seeds_outside = [[0] * len(species_names) for _ in years]
        return tracker

    def record(self, snapshot: ForestSnapshot, statistics: ForestYearStatistics | None = None) -> None:
        """
        
        Add one snapshot; optionally the statistics of the step that led to it (same year), whose
        seeds produced / lost outside the grid per species are kept. Without statistics (e.g. the
        initial state) the year counts zero seeds.
        
        """
        # check that the year is increasing and that all species are known
        if self._years and snapshot.year <= self._years[-1]:
            raise ValueError("Snapshots must be recorded in increasing year order.")

        unknown = set(snapshot.species_counts) - set(self.species_names)
        if statistics is not None:
            if statistics.year != snapshot.year:
                raise ValueError("Statistics and snapshot must be of the same year.")
            unknown |= set(statistics.seeds_produced_by_species) - set(self.species_names)
        if unknown:
            raise ValueError(f"Unknown species in snapshot: {sorted(unknown)}")

        counts = snapshot.species_counts
        produced = statistics.seeds_produced_by_species if statistics is not None else {}
        outside = statistics.seeds_outside_by_species if statistics is not None else {}
        self._years.append(snapshot.year)
        self._counts.append([counts.get(name, 0) for name in self.species_names])
        self._seeds_produced.append([produced.get(name, 0) for name in self.species_names])
        self._seeds_outside.append([outside.get(name, 0) for name in self.species_names])

    def record_edge_counts(self, year: int, distance_counts: pd.DataFrame) -> None:
        """Keep the `edge_distance_counts` of an already recorded year."""

        if year not in self._years:
            raise ValueError(f"Year {year} has not been recorded.")
        missing = set(self.species_names) - set(distance_counts.columns)
        if "cells" not in distance_counts.columns or missing:
            raise ValueError("distance_counts must have a 'cells' column and one column per species.")
        self._edge_counts[year] = distance_counts.copy()

    @property
    def edge_counts(self) -> dict[int, pd.DataFrame]:
        """Recorded `edge_distance_counts` by year."""
        return dict(self._edge_counts)

    # --- time series ------------------------------------------------------------------

    @property
    def years(self) -> np.ndarray:
        return np.asarray(self._years, dtype=np.int64)

    @property
    def species_counts(self) -> np.ndarray:
        """Integer array of shape (num_years, num_species)."""
        return np.asarray(self._counts, dtype=np.int64).reshape(len(self._years), len(self.species_names))

    @property
    def population(self) -> np.ndarray:
        return self.species_counts.sum(axis=1)

    @property
    def seeds_produced(self) -> np.ndarray:
        """Seeds produced per year and species (num_years, num_species); zero where not recorded."""
        return np.asarray(self._seeds_produced, dtype=np.int64).reshape(len(self._years), len(self.species_names))

    @property
    def seeds_outside(self) -> np.ndarray:
        """Seeds lost outside the grid per year and species (num_years, num_species)."""
        return np.asarray(self._seeds_outside, dtype=np.int64).reshape(len(self._years), len(self.species_names))

    @property
    def occupancy(self) -> np.ndarray:
        return self.population / self.capacity

    @property
    def species_cover(self) -> np.ndarray:
        """Share of grid cells held by each species (num_years, num_species)."""
        return self.species_counts / self.capacity

    @property
    def species_shares(self) -> np.ndarray:
        """Share of the population per species (num_years, num_species); NaN when empty."""
        population = self.population[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(population > 0, self.species_counts / population, np.nan)

    # --- point-in-time snapshot -------------------------------------------------------

    def at(self, year: int) -> SnapshotMetrics:
        """
        
        Metrics at an arbitrary recorded year.
        
        """

        idx = np.searchsorted(self.years, year)
        if idx >= len(self._years) or self._years[idx] != year:
            raise KeyError(f"Year {year} was not recorded.")

        counts = dict(zip(self.species_names, self._counts[idx], strict=True))
        population = sum(counts.values())
        return SnapshotMetrics(
            year=year,
            population=population,
            occupancy=population / self.capacity,
            species_counts=counts,
            species_shares={n: (c / population if population else float("nan")) for n, c in counts.items()},
            species_cover={n: c / self.capacity for n, c in counts.items()},
        )

    # --- colonisation -----------------------------------------------------------------

    def colonisation_years(self, cover_threshold: float) -> dict[str, float]:
        """
        
        First year each species covers at least `cover_threshold` of the grid; NaN if never.
        
        """

        if not 0 < cover_threshold <= 1:
            raise ValueError("cover_threshold must be in (0, 1].")

        reached = self.species_cover >= cover_threshold
        result: dict[str, float] = {}
        for j, name in enumerate(self.species_names):
            hits = np.flatnonzero(reached[:, j])
            result[name] = float(self.years[hits[0]]) if hits.size else float("nan")
        return result

    def to_frame(self) -> pd.DataFrame:
        """
        
        Long table: one row per (year, species).
        
        """

        years = np.repeat(self.years, len(self.species_names))
        return pd.DataFrame({
            "year": years,
            "species": np.tile(self.species_names, len(self._years)),
            "count": self.species_counts.ravel(),
            "cover": self.species_cover.ravel(),
            "share": self.species_shares.ravel(),
            "population": np.repeat(self.population, len(self.species_names)),
            "occupancy": np.repeat(self.occupancy, len(self.species_names)),
        })


class MonteCarloMetricsTracker:
    """
    
    Aggregates RunMetricsTrackers from independent runs with the same years and species.
    
    """

    def __init__(self, species_names: Sequence[str], capacity: int) -> None:
        self.species_names = tuple(species_names)
        self.capacity = capacity
        self.runs: list[RunMetricsTracker] = []
        self.seeds: list[int | None] = []

    def add_run(self, run: RunMetricsTracker, seed: int | None = None) -> None:
        if run.species_names != self.species_names or run.capacity != self.capacity:
            raise ValueError("Run has different species or grid capacity.")
        if self.runs and not np.array_equal(run.years, self.runs[0].years):
            raise ValueError("All runs must record the same years.")
        self.runs.append(run)
        self.seeds.append(seed)

    def __len__(self) -> int:
        return len(self.runs)

    @property
    def years(self) -> np.ndarray:
        if not self.runs:
            raise ValueError("No runs recorded.")
        return self.runs[0].years

    def _stack(self, attribute: str) -> np.ndarray:
        """Shape (num_runs, num_years[, num_species])."""
        if not self.runs:
            raise ValueError("No runs recorded.")
        return np.stack([getattr(run, attribute) for run in self.runs])

    def to_frame(self) -> pd.DataFrame:
        """
        
        Long table over all runs: one row per (run, year, species).
        
        """

        frames = []
        for i, (run, seed) in enumerate(zip(self.runs, self.seeds, strict=True)):
            frame = run.to_frame()
            frame.insert(0, "seed", seed)
            frame.insert(0, "run", i)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def seed_loss_frame(self) -> pd.DataFrame:
        """
        One row per (run, species): seeds produced and lost outside the grid over all recorded
        years, and the share lost (NaN if the species produced no seeds).
        """

        frames = []
        for i, (run, seed) in enumerate(zip(self.runs, self.seeds, strict=True)):
            produced = run.seeds_produced.sum(axis=0)
            outside = run.seeds_outside.sum(axis=0)
            frames.append(pd.DataFrame({
                "run": i,
                "seed": seed,
                "species": self.species_names,
                "seeds_produced": produced,
                "seeds_outside": outside,
                "share_outside": np.where(produced > 0, outside / np.maximum(produced, 1), np.nan),
            }))
        return pd.concat(frames, ignore_index=True)

    def edge_summary(self, year: int, band: int) -> pd.DataFrame:
        """
        Edge zone (outer `band` cells) vs interior at `year`: one row per (run, species) with the
        columns of `edge_interior_summary`. Every run must have edge counts recorded for `year`.
        """

        frames = []
        for i, (run, seed) in enumerate(zip(self.runs, self.seeds, strict=True)):
            if year not in run.edge_counts:
                raise KeyError(f"Run {i} has no edge counts for year {year}.")
            frame = edge_interior_summary(run.edge_counts[year], band).reset_index()
            frame.insert(0, "seed", seed)
            frame.insert(0, "run", i)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def summary(self, quantiles: Sequence[float] = DEFAULT_QUANTILES) -> pd.DataFrame:
        """
        
        Per (year, species): mean, std and quantiles of count, cover and share across runs.
        
        """

        grouped = self.to_frame().groupby(["year", "species"], sort=False)[["count", "cover", "share", "occupancy"]]
        parts = {"mean": grouped.mean(), "std": grouped.std(ddof=1)}
        for q in quantiles:
            parts[f"q{round(q * 100):02d}"] = grouped.quantile(q)
        result = pd.concat(parts, axis=1)  # columns: (statistic, metric)
        return result.swaplevel(axis=1).sort_index(axis=1)  # columns: (metric, statistic)

    def at(self, year: int) -> pd.DataFrame:
        """
        
        Point-in-time distribution across runs: one row per (run, species) at `year`.
        
        """

        frame = self.to_frame()
        if year not in set(frame["year"]):
            raise KeyError(f"Year {year} was not recorded.")
        return frame[frame["year"] == year].reset_index(drop=True)

    def colonisation_years(self, cover_threshold: float) -> pd.DataFrame:
        """
        
        First year each species reaches `cover_threshold`, one row per run.
        
        """

        return pd.DataFrame(
            [run.colonisation_years(cover_threshold) for run in self.runs],
            index=pd.Index(self.seeds, name="seed"),
        )

    def colonisation_summary(self, cover_threshold: float) -> pd.DataFrame:
        """
        
        Per species: share of runs that reached the threshold, and mean/std/median of the year.
        
        """

        years = self.colonisation_years(cover_threshold)
        return pd.DataFrame({
            "reached_pct": years.notna().mean() * 100,
            "mean_year": years.mean(),
            "std_year": years.std(ddof=1),
            "median_year": years.median(),
        })

    # --- winners ----------------------------------------------------------------------

    def winners(self, year: int) -> pd.Series:
        """
        Winning species of every run at `year`: the species with the most trees.

        A run where several species share the largest count is labelled `TIE_LABEL`, an empty
        forest `EMPTY_LABEL`. Indexed by seed, in run order.
        """

        idx = np.flatnonzero(self.years == year)
        if idx.size == 0:
            raise KeyError(f"Year {year} was not recorded.")

        counts = self._stack("species_counts")[:, idx[0], :]  # (num_runs, num_species)
        top = counts.max(axis=1, keepdims=True)
        labels = []
        for row, best in zip(counts, top[:, 0], strict=True):
            leaders = np.flatnonzero(row == best)
            if best == 0:
                labels.append(EMPTY_LABEL)
            elif leaders.size > 1:
                labels.append(TIE_LABEL)
            else:
                labels.append(self.species_names[leaders[0]])
        return pd.Series(labels, index=pd.Index(self.seeds, name="seed"), name=f"winner_{year}")

    def win_probabilities(self, year: int, confidence: float = DEFAULT_CONFIDENCE) -> pd.DataFrame:
        """
        Per species: number of runs won at `year`, the win probability and its Wilson confidence
        interval. Ties and empty forests count as a win for no species, so the probabilities may
        sum to less than one.
        """

        winners = self.winners(year)
        runs = len(winners)
        rows = []
        for name in self.species_names:
            wins = int((winners == name).sum())
            low, high = wilson_interval(wins, runs, confidence)
            rows.append({"wins": wins, "runs": runs, "probability": wins / runs, "ci_low": low, "ci_high": high})
        return pd.DataFrame(rows, index=pd.Index(self.species_names, name="species"))


# --- parameter sweeps ---------------------------------------------------------------------
# A sweep maps parameter settings (tuples of values, one per parameter name) to the Monte Carlo
# result at that setting. These functions compare the winners between settings.

WIN_COLUMNS = ("wins", "runs", "probability", "ci_low", "ci_high")


def sweep_win_table(
    trackers: Mapping[tuple[float, ...], MonteCarloMetricsTracker],
    parameter_names: Sequence[str],
    year: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> pd.DataFrame:
    """
    Long table of win probabilities at `year` over a sweep: one row per (parameter setting, species),
    with one column per parameter, `species` and the columns of `win_probabilities`.
    """

    if not trackers:
        raise ValueError("The sweep has no parameter settings.")

    frames = []
    for point, monte_carlo in trackers.items():
        if len(point) != len(parameter_names):
            raise ValueError(f"Setting {point} does not match parameters {tuple(parameter_names)}.")
        frame = monte_carlo.win_probabilities(year, confidence).reset_index()
        for name, value in zip(parameter_names, point, strict=True):
            frame.insert(len(frame.columns) - len(WIN_COLUMNS) - 1, name, value)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def most_likely_winners(win_table: pd.DataFrame, parameter_names: Sequence[str]) -> pd.DataFrame:
    """
    Per parameter setting: the species with the highest win probability (`TIE_LABEL` if several share
    it, `EMPTY_LABEL` if no species won any run) and that probability.
    """

    rows = []
    for point, group in win_table.groupby(list(parameter_names), sort=True):
        point = point if isinstance(point, tuple) else (point,)
        best = group["probability"].max()
        leaders = group.loc[group["probability"] == best, "species"].tolist()
        if best == 0:
            winner = EMPTY_LABEL
        elif len(leaders) > 1:
            winner = TIE_LABEL
        else:
            winner = leaders[0]
        rows.append({**dict(zip(parameter_names, point, strict=True)), "winner": winner, "probability": best})
    return pd.DataFrame(rows)


def _intervals_disjoint(a: pd.Series, b: pd.Series) -> bool:
    return bool(a["ci_high"] < b["ci_low"] or b["ci_high"] < a["ci_low"])


def winner_changes(win_table: pd.DataFrame, parameter_names: Sequence[str]) -> pd.DataFrame:
    """
    Pairs of neighbouring parameter settings whose most likely winner differs.

    Neighbours differ in one parameter (`parameter`) by one step between consecutive swept values
    (`from` → `to`), with all other parameters equal (their values are in their own columns; the
    column of the varied parameter itself is NaN, as its values are in `from` / `to`). For
    the old and the new winner, `*_p_before` / `*_p_after` are its win probabilities at the two
    settings. A change is `significant` if, for at least one of the two species, the confidence
    intervals at the two settings do not overlap, i.e. the switch is unlikely to be just random
    variation between runs.
    """

    names = list(parameter_names)
    winners = most_likely_winners(win_table, names)
    by_point = win_table.set_index([*names, "species"])

    rows = []
    for axis in names:
        others = [name for name in names if name != axis]
        groups = winners.groupby(others, sort=True) if others else [((), winners)]
        for _, group in groups:
            group = group.sort_values(axis)
            for (_, before), (_, after) in zip(group.iloc[:-1].iterrows(), group.iloc[1:].iterrows(), strict=True):
                if before["winner"] == after["winner"]:
                    continue
                row = {"parameter": axis, "from": before[axis], "to": after[axis]}
                row.update({name: before[name] for name in others})
                row.update({"winner_from": before["winner"], "winner_to": after["winner"]})

                significant = False
                for role in ("winner_from", "winner_to"):
                    species = row[role]
                    if species in (TIE_LABEL, EMPTY_LABEL):
                        row[f"{role}_p_before"] = row[f"{role}_p_after"] = float("nan")
                        continue
                    at_before = by_point.loc[(*[before[n] for n in names], species)]
                    at_after = by_point.loc[(*[after[n] for n in names], species)]
                    row[f"{role}_p_before"] = at_before["probability"]
                    row[f"{role}_p_after"] = at_after["probability"]
                    significant |= _intervals_disjoint(at_before, at_after)
                row["significant"] = significant
                rows.append(row)

    columns = [
        "parameter", "from", "to", *names, "winner_from", "winner_to",
        "winner_from_p_before", "winner_from_p_after", "winner_to_p_before", "winner_to_p_after", "significant",
    ]
    return pd.DataFrame(rows, columns=columns)


# --- edge effects -------------------------------------------------------------------------
# Seeds that land outside the grid are lost, and cells outside the grid cast no shade. Both act
# most strongly near the border, so the composition there can differ from the interior.


def edge_distance_counts(
    snapshot: ForestSnapshot,
    grid: ForestGrid,
    species_names: Sequence[str],
) -> pd.DataFrame:
    """
    Trees per species by distance to the grid edge, in cells (0 = cells on the border).

    `grid` gives the geometry (rows, cols, cell size); tree positions are mapped to cells exactly
    as in the simulation. Index `distance`; column `cells` is the number of grid cells at that
    distance, then one count column per species.
    """

    unknown = set(snapshot.species_counts) - set(species_names)
    if unknown:
        raise ValueError(f"Unknown species in snapshot: {sorted(unknown)}")

    rows_idx = np.arange(grid.rows)[:, None]
    cols_idx = np.arange(grid.cols)[None, :]
    distance = np.minimum(
        np.minimum(rows_idx, grid.rows - 1 - rows_idx),
        np.minimum(cols_idx, grid.cols - 1 - cols_idx),
    )
    num_distances = int(distance.max()) + 1

    frame = pd.DataFrame(
        {"cells": np.bincount(distance.ravel(), minlength=num_distances)},
        index=pd.RangeIndex(num_distances, name="distance"),
    )

    xs = np.array([tree.x for tree in snapshot.trees], dtype=float)
    ys = np.array([tree.y for tree in snapshot.trees], dtype=float)
    rows, cols = grid.positions_to_cells(xs, ys)
    if not grid.in_bounds_mask(rows, cols).all():
        raise ValueError("Snapshot has trees outside the grid.")

    tree_distance = distance[rows, cols]
    species = np.array([tree.species for tree in snapshot.trees], dtype=object)
    for name in species_names:
        frame[name] = np.bincount(tree_distance[species == name], minlength=num_distances)
    return frame


def edge_interior_summary(distance_counts: pd.DataFrame, band: int) -> pd.DataFrame:
    """
    Compare the edge zone (distance to the edge < `band` cells) with the interior.

    Per species: `*_cover` is the share of the zone's cells the species holds, `*_share` its share
    of the zone's trees (NaN if the zone has no trees). Takes the output of `edge_distance_counts`.
    """

    max_distance = int(distance_counts.index.max())
    if not 1 <= band <= max_distance:
        raise ValueError(f"band must be between 1 and {max_distance} cells, so both zones have cells.")

    is_edge = distance_counts.index < band
    species = distance_counts.columns.drop("cells")
    zones = {"edge": distance_counts[is_edge].sum(), "interior": distance_counts[~is_edge].sum()}

    result = {}
    for zone, totals in zones.items():
        counts = totals[species]
        trees = counts.sum()
        result[f"{zone}_cover"] = counts / totals["cells"]
        result[f"{zone}_share"] = counts / trees if trees else counts * np.nan
    return pd.DataFrame(result).rename_axis("species")
