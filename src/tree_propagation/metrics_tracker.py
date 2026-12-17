"""

Per-year forest metrics for one run, and their aggregation over Monte Carlo runs.

"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tree_propagation.models import ForestSnapshot

DEFAULT_QUANTILES = (0.05, 0.5, 0.95)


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

    def record(self, snapshot: ForestSnapshot) -> None:
        """
        
        Add one snapshot;
        
        """
        # check that the year is increasing and that all species are known
        if self._years and snapshot.year <= self._years[-1]:
            raise ValueError("Snapshots must be recorded in increasing year order.")

        unknown = set(snapshot.species_counts) - set(self.species_names)
        if unknown:
            raise ValueError(f"Unknown species in snapshot: {sorted(unknown)}")

        counts = snapshot.species_counts
        self._years.append(snapshot.year)
        self._counts.append([counts.get(name, 0) for name in self.species_names])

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
