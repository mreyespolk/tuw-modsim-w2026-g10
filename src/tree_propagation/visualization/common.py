from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tree_propagation.models import ForestSnapshot, SeedShadowResult
from tree_propagation.types import DispersalType
from tree_propagation.wind_config import (
    DEFAULT_WIND_ROSE,
    NUM_SECTORS,
    WindDirection,
    WindRose,
    bearing_to_sector_index,
)

# Bidirectional compass transects as (positive_direction, negative_direction) travel sectors.
TRANSECT_SPECS: tuple[tuple[WindDirection, WindDirection], ...] = (
    (WindDirection.N, WindDirection.S),
    (WindDirection.E, WindDirection.W),
    (WindDirection.NE, WindDirection.SW),
    (WindDirection.SE, WindDirection.NW),
)


@dataclass(frozen=True)
class TransectSeries:
    """Binned signed-distance histogram and theoretical density curve for one compass transect."""

    title: str
    pos_label: str
    neg_label: str
    bin_centers: np.ndarray
    bin_width: float
    empirical_density: np.ndarray
    seed_count: int
    x_neg: np.ndarray
    pdf_neg: np.ndarray
    x_pos: np.ndarray
    pdf_pos: np.ndarray


def default_distance_limit(r_bar: float) -> float:
    """Distance-axis upper limit used when there are no seeds to derive it from (5·r̄, at least 1 m)."""
    return max(r_bar * 5.0, 1.0)


def exponential_pdf(x: np.ndarray, r_bar: float, weight: float = 1.0) -> np.ndarray:
    """Density of Exp(r̄) at |x|, scaled by `weight`; all zeros when r̄ <= 0."""
    if r_bar <= 0.0:
        return np.zeros_like(x, dtype=float)
    return (weight / r_bar) * np.exp(-np.abs(x) / r_bar)


def compute_distance_rings(r_bar: float) -> tuple[float, float, float]:
    """Radii (median, mean, 95% quantile) of the Exp(r̄) distance distribution."""
    return r_bar * float(np.log(2.0)), r_bar, r_bar * float(np.log(20.0))


def exp_pdf_label(r_bar: float) -> str:
    """Legend label for the theoretical Exp(r̄) density curve."""
    return f"Exp PDF (r̄ = {r_bar:.2f} m)"


def compass_label_positions(margin: float = 0.03) -> list[tuple[str, tuple[float, float]]]:
    """Returns normalized (x, y) axis-domain coordinates for N, S, E, W labels."""
    return [
        ("N", (0.5, 1.0 - margin)),
        ("S", (0.5, margin)),
        ("E", (1.0 - margin, 0.5)),
        ("W", (margin, 0.5)),
    ]


def compute_plot_extent(result: SeedShadowResult, padding: float = 1.05) -> float:
    """Computes a safe symmetric axis limit, falling back when no seeds exist."""
    fallback = max(result.theoretical_mean_radius * 2.0, 1.0)
    if result.is_empty:
        return fallback
    raw_max = float(max(np.abs(result.xs).max(), np.abs(result.ys).max()))
    return raw_max * padding if raw_max > 0 else fallback


def compute_sector_boundary_endpoints(
    max_extent: float, scale: float = 1.1, num_sectors: int = NUM_SECTORS
) -> list[tuple[float, float]]:
    """Computes (x1, y1) endpoints from (0, 0) for wind-sector boundary rays."""
    step_deg = 360.0 / num_sectors
    half_step_deg = step_deg / 2.0
    radius = max_extent * scale
    endpoints: list[tuple[float, float]] = []
    for boundary_deg in np.arange(half_step_deg, 360.0, step_deg):
        rad = np.deg2rad(boundary_deg)
        endpoints.append((float(radius * np.sin(rad)), float(radius * np.cos(rad))))
    return endpoints


def compute_exponential_pdf_curve(
    result: SeedShadowResult, num_points: int = 300
) -> tuple[np.ndarray, np.ndarray]:
    """Computes (x_grid, pdf) for the theoretical Exp(r_bar) density overlay."""
    r_bar = result.theoretical_mean_radius
    if not result.is_empty:
        grid_max = float(np.percentile(result.distances, 99.5))
    else:
        grid_max = default_distance_limit(r_bar)

    x_grid = np.linspace(0.0, max(grid_max, 1e-6), num_points)
    return x_grid, exponential_pdf(x_grid, r_bar)


def compute_directional_transects(
    result: SeedShadowResult,
    wind_rose: WindRose = DEFAULT_WIND_ROSE,
    half_bins: int = 30,
    max_dist: float | None = None,
) -> list[TransectSeries]:
    """Splits seeds into 4 bidirectional compass transects and computes signed-distance densities."""
    r_bar = result.theoretical_mean_radius
    if max_dist is not None:
        upper_dist = max(max_dist, 1e-6)
    elif result.is_empty:
        upper_dist = default_distance_limit(r_bar)
    else:
        upper_dist = max(float(np.percentile(result.distances, 99.5)), r_bar * 2.0, 1.0)

    # Symmetric edges around 0.0 so positive and negative directions never share a center bin
    bin_edges = np.linspace(-upper_dist, upper_dist, 2 * half_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = float(bin_edges[1] - bin_edges[0])

    if not result.is_empty:
        # Travel bearing clockwise from North (+x = East, +y = North)
        sectors = bearing_to_sector_index(np.rad2deg(np.arctan2(result.xs, result.ys)))
    else:
        sectors = np.array([], dtype=int)

    x_pos = np.linspace(0.0, upper_dist, 150)
    x_neg = np.linspace(-upper_dist, 0.0, 150)
    total_seeds = result.total_seeds

    # Non-wind dispersal is isotropic: every travel sector is equally likely.
    travel_rose = wind_rose if result.dispersal_type == DispersalType.WIND else WindRose.uniform()

    transects: list[TransectSeries] = []
    for pos_dir, neg_dir in TRANSECT_SPECS:
        pdf_pos = exponential_pdf(x_pos, r_bar, weight=travel_rose.downwind_probability(pos_dir))
        pdf_neg = exponential_pdf(x_neg, r_bar, weight=travel_rose.downwind_probability(neg_dir))

        if total_seeds > 0:
            pos_dists = result.distances[sectors == pos_dir.sector_index]
            neg_dists = -result.distances[sectors == neg_dir.sector_index]
            signed_dists = np.concatenate([neg_dists, pos_dists])
            counts, _ = np.histogram(signed_dists, bins=bin_edges)
            empirical_density = counts / (total_seeds * bin_width)
            seed_count = int(signed_dists.size)
        else:
            empirical_density = np.zeros_like(bin_centers)
            seed_count = 0

        transects.append(
            TransectSeries(
                title=f"{neg_dir.name} ← 0 → {pos_dir.name}",
                pos_label=pos_dir.name,
                neg_label=neg_dir.name,
                bin_centers=bin_centers,
                bin_width=bin_width,
                empirical_density=empirical_density,
                seed_count=seed_count,
                x_neg=x_neg,
                pdf_neg=pdf_neg,
                x_pos=x_pos,
                pdf_pos=pdf_pos,
            )
        )

    return transects


# region Forest simulation

# Species colours shared by all forest plots (Plotly app and Matplotlib GIF/report figures).
SPECIES_COLORS: dict[str, str] = {
    "Ahorn": "#2E86AB",
    "Akazie": "#E67E22",
    "Buche": "#26734D",
    "Esche": "#9467BD",
    "Kastanie": "#8C564B",
    "Kiefer": "#7F7F7F",
    "Kirsche": "#E377C2",
    "Linde": "#BCBD22",
    "Pappel": "#D62728",
    "Platane": "#17BECF",
    "Zürgelbaum": "#90BE6D",
}

SPECIES_COLORS2: dict[str, str] = {
        "Ahorn": "#1a0099", # Deep indigo
        "Akazie": "#ff5500", # Pure orange
        "Buche":"#00802b", # Cool pine green
        "Esche": "#7700b3", # Deep violet
        "Kastanie": "#006666", # Dark teal
        "Kiefer": "#111111", # Jet black
        "Kirsche": "#e6008a", # Hot magenta
        "Linde": "#592500", # Dark chocolate brown
        "Pappel":  "#ffcc00", # Pure yellow
        "Platane": "#00bfff", # Bright cyan
        "Zürgelbaum":"#cc0000", # Pure red
        
    }


def get_species_color(name: str) -> str:
    """Get the colour for a species, falling back to grey if unknown."""
    return SPECIES_COLORS.get(name, "#888888")


def thin_forest_history(
    history: Sequence[ForestSnapshot],
    year_step: int,
) -> list[ForestSnapshot]:
    """Keep every `year_step`-th year (counted from the first snapshot) plus the final snapshot."""

    first_year = history[0].year
    thinned = [
        snapshot for snapshot in history
        if (snapshot.year - first_year) % year_step == 0
    ]

    if thinned[-1] is not history[-1]:
        thinned.append(history[-1])

    return thinned


# Heatmap colouring: a tree's species colour is mixed with white; strength grows linearly from
# MIN_HEIGHT_SHADE at k = 0 to 1 at the species' maximal height class K. Empty cells are white.
MIN_HEIGHT_SHADE = 0.3
DEFAULT_SPECIES_COLOR = "#888888"
EMPTY_CELL_RGB = (1.0, 1.0, 1.0)


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """Convert ``"#RRGGBB"`` to an RGB triple in [0, 1]."""
    value = color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Expected a '#RRGGBB' colour, got {color!r}.")
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def forest_snapshot_grids(
    snapshot: ForestSnapshot,
    rows: int,
    cols: int,
    cell_size: float,
    species_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise a snapshot into ``(species_grid, height_grid)``, both ``(rows, cols)`` int arrays.

    ``species_grid`` holds the index into `species_names` of the tree in each cell and
    ``height_grid`` its height class; both are ``-1`` for empty cells. Cells are derived from the
    trees' metre positions (``row = ⌊y / Δ⌋``, ``col = ⌊x / Δ⌋``), as in `ForestGrid`.
    """

    species_grid = np.full((rows, cols), -1, dtype=np.int16)
    height_grid = np.full((rows, cols), -1, dtype=np.int16)

    trees = snapshot.trees
    if not trees:
        return species_grid, height_grid

    index_by_name = {name: i for i, name in enumerate(species_names)}
    unknown = {tree.species for tree in trees} - index_by_name.keys()
    if unknown:
        raise ValueError(f"Species not in 'species_names': {sorted(unknown)}")

    count = len(trees)
    xs = np.fromiter((tree.x for tree in trees), dtype=float, count=count)
    ys = np.fromiter((tree.y for tree in trees), dtype=float, count=count)
    species = np.fromiter((index_by_name[tree.species] for tree in trees), dtype=np.int16, count=count)
    heights = np.fromiter((tree.height_class for tree in trees), dtype=np.int16, count=count)

    row_idx = np.floor(ys / cell_size).astype(np.intp)
    col_idx = np.floor(xs / cell_size).astype(np.intp)
    inside = (row_idx >= 0) & (row_idx < rows) & (col_idx >= 0) & (col_idx < cols)

    species_grid[row_idx[inside], col_idx[inside]] = species[inside]
    height_grid[row_idx[inside], col_idx[inside]] = heights[inside]
    return species_grid, height_grid


def forest_heatmap_rgb(
    species_grid: np.ndarray,
    height_grid: np.ndarray,
    species_names: Sequence[str],
    max_height_classes: Sequence[int] | None = None,
    min_shade: float = MIN_HEIGHT_SHADE,
    empty_rgb: tuple[float, float, float] = EMPTY_CELL_RGB,
) -> np.ndarray:
    """RGB image ``(rows, cols, 3)`` in [0, 1] of a rasterised forest (see `forest_snapshot_grids`).

    Each occupied cell gets its species colour (`SPECIES_COLORS`). With `max_height_classes`
    (one K per species, aligned with `species_names`), shorter trees are lighter: the colour is
    mixed with white at strength ``min_shade + (1 − min_shade) · k / K``. Without it, every tree
    gets its full species colour. Empty cells get `empty_rgb` (white by default).
    """

    if not 0 <= min_shade <= 1:
        raise ValueError("'min_shade' must be between 0 and 1.")
    if max_height_classes is not None and len(max_height_classes) != len(species_names):
        raise ValueError("'max_height_classes' must have one entry per species.")

    palette = np.array([hex_to_rgb(SPECIES_COLORS.get(name, DEFAULT_SPECIES_COLOR)) for name in species_names])

    rgb = np.empty((*species_grid.shape, 3), dtype=float)
    rgb[:] = empty_rgb

    occupied = species_grid >= 0
    species = species_grid[occupied]
    base = palette[species]

    if max_height_classes is None:
        strength = np.ones(len(species))
    else:
        k_max = np.asarray(max_height_classes, dtype=float)[species]
        fraction = np.clip(height_grid[occupied] / k_max, 0.0, 1.0)
        strength = min_shade + (1 - min_shade) * fraction

    rgb[occupied] = 1 - (1 - base) * strength[:, None]
    return rgb


def species_share_series(
    history: Sequence[ForestSnapshot],
    species_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Species shares of the population over time.

    Returns ``(years, shares)``: ``years`` has one entry per snapshot, ``shares`` has shape
    ``(len(species_names), len(history))`` in percent of that year's population (columns sum to
    100, or to 0 in a year without trees).
    """

    years = np.array([snapshot.year for snapshot in history], dtype=float)
    counts = np.array(
        [[snapshot.species_counts.get(name, 0) for snapshot in history] for name in species_names],
        dtype=float,
    ).reshape(len(species_names), len(history))
    population = np.array([snapshot.population for snapshot in history], dtype=float)

    shares = np.divide(100 * counts, population, out=np.zeros_like(counts), where=population > 0)
    return years, shares


def sector_share_series(
    history: Sequence[ForestSnapshot],
    rows: int,
    cols: int,
    cell_size: float,
    species_names: Sequence[str],
    grid_divisions: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Species shares (%) over time in a `grid_divisions × grid_divisions` spatial partition.

    Returns ``(years, shares)`` where ``shares`` has shape
    ``(grid_divisions, grid_divisions, len(species_names), len(history))``, with row 0 at the
    northern edge and column 0 at the western edge.
    """

    n_species = len(species_names)
    n_steps = len(history)
    years = np.array([snapshot.year for snapshot in history], dtype=float)
    counts = np.zeros((grid_divisions, grid_divisions, n_species, n_steps), dtype=float)

    row_edges = np.linspace(0, rows, grid_divisions + 1)
    col_edges = np.linspace(0, cols, grid_divisions + 1)

    for t_idx, snapshot in enumerate(history):
        species_grid, _ = forest_snapshot_grids(snapshot, rows, cols, cell_size, species_names)
        occ_rows, occ_cols = np.nonzero(species_grid >= 0)
        if occ_rows.size == 0:
            continue

        c_bins = np.clip(np.searchsorted(col_edges, occ_cols, side="right") - 1, 0, grid_divisions - 1)
        r_bins = (grid_divisions - 1) - np.clip(
            np.searchsorted(row_edges, occ_rows, side="right") - 1, 0, grid_divisions - 1
        )
        np.add.at(counts, (r_bins, c_bins, species_grid[occ_rows, occ_cols], t_idx), 1.0) # type: ignore

    totals = counts.sum(axis=2, keepdims=True)
    shares = np.divide(100.0 * counts, totals, out=np.zeros_like(counts), where=totals > 0)
    return years, shares

# endregion