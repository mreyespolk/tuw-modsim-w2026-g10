from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import patches
from matplotlib.animation import FuncAnimation
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tree_propagation.models import ForestSnapshot, SeedShadowResult
from tree_propagation.species_config import SpeciesConfig
from tree_propagation.types import DispersalType
from tree_propagation.visualization.common import (
    compass_label_positions,
    compute_exponential_pdf_curve,
    compute_plot_extent,
    compute_sector_boundary_endpoints,
    exp_pdf_label,
    forest_heatmap_rgb,
    forest_snapshot_grids,
    get_species_color,
    sector_share_series,
    species_share_series,
    thin_forest_history,
)


def _new_axes(size: tuple[int, int], title: str) -> plt.Axes:  # type: ignore
    """Creates a standalone single-Axes figure with a white background and a title."""
    _fig, ax = plt.subplots(1, figsize=size, facecolor="#FFFFFF")
    ax.set_title(title)
    return ax


def draw_wind_rose_boundaries(ax: plt.Axes, max_extent: float, **style_kwargs) -> None:  # type: ignore
    """Draws radial wind sector boundary rays from (0, 0) out past max_extent."""
    style = {
        "color": "gray",
        "linewidth": 1,
        "linestyle": "--",
        "alpha": 0.6,
        "zorder": 1,
        **style_kwargs,
    }

    for x1, y1 in compute_sector_boundary_endpoints(max_extent, scale=1.1):
        ax.plot([0, x1], [0, y1], **style)


def draw_compass_labels(ax: plt.Axes, margin: float = 0.03, **style_kwargs) -> None:  # type: ignore
    """Pins N/S/E/W labels to the inner edges of an Axes frame."""
    style = {
        "ha": "center",
        "va": "center",
        "fontweight": "bold",
        "color": "dimgray",
        "fontsize": 11,
        "zorder": 5,
        **style_kwargs,
    }
    for label, (lx, ly) in compass_label_positions(margin=margin):
        ax.text(lx, ly, label, transform=ax.transAxes, **style)


def draw_parent(ax: plt.Axes, origin: tuple[float, float] = (0.0, 0.0), **style_kwargs) -> None:  # type: ignore
    x0, y0 = origin
    style = {
        "marker": "X",
        "s": 10,
        "facecolor": "deeppink",
        "edgecolor": "black",
        "linewidth": 1.2,
        "label": f"Parent Tree ({x0:g}, {y0:g})",
        "zorder": 4,
        **style_kwargs,
    }
    ax.scatter([x0], [y0], **style)


def draw_mean_radius(ax: plt.Axes, mean_radius: float, origin: tuple[float, float] = (0.0, 0.0)) -> None:  # type: ignore
    ax.add_patch(
        patches.Circle(
            origin,
            radius=mean_radius,
            fill=False,
            edgecolor="red",
            alpha=0.75,
            linewidth=2,
            label=f"Theoretical Mean ({mean_radius:.2f} m)",
            zorder=3,
        )
    )


def plot_seed_shadow(
    result: SeedShadowResult,
    ax_scatter: plt.Axes | None = None,  # type: ignore
    size: tuple[int, int] = (12, 12),
    max_extent: float | None = None,
    **style_kwargs,
) -> plt.Axes:  # type: ignore
    style = {
        "s": 3,
        "alpha": 0.15,
        "linewidth": 1,
        "edgecolors": "black",
        "color": "green",
        **style_kwargs,
    }

    if ax_scatter is None:
        ax_scatter = _new_axes(size, f"Seed shadow for species {result.species}")

    if max_extent is None:
        max_extent = compute_plot_extent(result)

    ax_scatter.set_facecolor("#FDF1D6")
    if not result.is_empty:
        sns.scatterplot(
            x=result.xs,
            y=result.ys,
            ax=ax_scatter,
            label="seeds",
            **style,
        )

    ax_scatter.set_xlim(-max_extent, max_extent)
    ax_scatter.set_ylim(-max_extent, max_extent)
    ax_scatter.set_xlabel("X\n(W <- -> E)", fontweight="bold")
    ax_scatter.set_ylabel(
        "Y\n(S ↓ ↑ N)",
        rotation=0,
        fontweight="bold",
        labelpad=22,
        va="center",
    )

    if result.dispersal_type == DispersalType.WIND:
        draw_wind_rose_boundaries(ax=ax_scatter, max_extent=max_extent)
    draw_compass_labels(ax=ax_scatter)
    draw_parent(ax=ax_scatter, s=20)
    draw_mean_radius(ax=ax_scatter, mean_radius=result.theoretical_mean_radius)
    ax_scatter.set_aspect("equal", "box")

    return ax_scatter


def plot_distance_histogram(
    result: SeedShadowResult,
    ax_distance: plt.Axes | None = None,  # type: ignore
    size: tuple[int, int] = (12, 12),
    max_dist: float | None = None,
    **style_kwargs,
) -> plt.Axes:  # type: ignore
    if ax_distance is None:
        ax_distance = _new_axes(size, f"Dispersal distance histogram for species {result.species}")

    dists = result.distances
    r_bar = result.theoretical_mean_radius

    if not result.is_empty:
        empirical_mean = float(np.mean(dists))
        sns.histplot(
            x=dists,
            bins=60,
            binrange=(0, float(dists.max())),
            stat="density",
            color="steelblue",
            alpha=0.6,
            edgecolor="white",
            linewidth=0.5,
            label="Simulated",
            ax=ax_distance,
        )

        ax_distance.axvline(
            x=empirical_mean,
            color="black",
            linewidth=2,
            linestyle=":",
        )
        ax_distance.annotate(
            f"Sample mean = {empirical_mean:.2f} m",
            xy=(empirical_mean, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(6, -6),
            textcoords="offset points",
            ha="left",
            va="top",
            color="black",
        )

    x_grid, pdf = compute_exponential_pdf_curve(result)
    ax_distance.plot(
        x_grid,
        pdf,
        color="red",
        linewidth=2,
        linestyle="--",
        label=exp_pdf_label(r_bar),
    )

    if max_dist is not None:
        ax_distance.set_xlim(0, max_dist)
    else:
        ax_distance.set_xlim(left=0)

    ax_distance.set_xlabel("Distance r [m]", fontweight="bold")
    ax_distance.set_ylabel("Probability Density", fontweight="bold")
    ax_distance.legend(loc="upper right")

    return ax_distance


def plot_simulated_seed_shadow_and_distance_histogram(
    result: SeedShadowResult,
    size: tuple[float, float] = (10, 4.8),
    max_extent: float | None = None,
    max_dist: float | None = None,
) -> plt.Figure:  # type: ignore
    fig, (ax_scatter, ax_distance) = plt.subplots(
        1,
        2,
        figsize=size,
        facecolor="#FFFFFF",
        gridspec_kw={"wspace": 0.28},
    )
    fig.suptitle(
        f"{result.species} ({result.dispersal_type.value}, n = {result.num_instances} simulations)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    plot_seed_shadow(result=result, ax_scatter=ax_scatter, max_extent=max_extent)
    plot_distance_histogram(result=result, ax_distance=ax_distance, max_dist=max_dist)
    ax_distance.set_box_aspect(1)

    # Remove per-axes legends that overlap "N" and "Sample mean"
    if ax_scatter.get_legend():
        ax_scatter.get_legend().remove()
    if ax_distance.get_legend():
        ax_distance.get_legend().remove()

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="green",
            markeredgecolor="black",
            alpha=0.5,
            markersize=5,
            label="Seeds",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor="deeppink",
            markeredgecolor="black",
            markersize=7,
            label="Parent (0, 0)",
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linewidth=2,
            alpha=0.75,
            label=f"Mean Radius ({result.theoretical_mean_radius:.2f} m)",
        ),
        Patch(
            facecolor="steelblue",
            edgecolor="white",
            alpha=0.6,
            label="Simulated",
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linewidth=2,
            linestyle="--",
            label=f"Exp PDF (r̄ = {result.theoretical_mean_radius:.2f} m)",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=2,
            linestyle=":",
            label="Sample Mean",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=3,
        frameon=True,
        fontsize=8.5,
    )

    return fig


def plot_species_seed_shadow_grid(
    results: list[SeedShadowResult],
    max_extent: float | None = None,
    max_dist: float | None = None,
    num_rows: int | None = None,
    row_height: float = 3.1,
    fig_width: float = 9.0,
) -> plt.Figure:  # type: ignore
    """Plots a multi-row comparison grid of seed shadows and radial distance histograms."""
    if not results:
        raise ValueError("results must contain at least one SeedShadowResult.")

    if max_extent is None:
        max_extent = max(compute_plot_extent(r) for r in results)
    if max_dist is None:
        max_dist = max((float(r.distances.max()) for r in results if not r.is_empty), default=1.0)

    n = len(results)
    total_rows = max(n, num_rows or n)
    fig, axes = plt.subplots(
        total_rows,
        2,
        figsize=(fig_width, row_height * total_rows),
        facecolor="#FFFFFF",
        gridspec_kw={"wspace": 0.25, "hspace": 0.28},
    )
    if total_rows == 1:
        axes = axes.reshape(1, 2)

    for idx in range(total_rows):
        ax_scatter, ax_dist = axes[idx]
        if idx >= n:
            ax_scatter.axis("off")
            ax_dist.axis("off")
            continue

        result = results[idx]
        plot_seed_shadow(result=result, ax_scatter=ax_scatter, max_extent=max_extent)
        plot_distance_histogram(result=result, ax_distance=ax_dist, max_dist=max_dist)
        ax_dist.set_box_aspect(1)

        ax_scatter.set_title(
            f"{result.species} ({result.dispersal_type.value})",
            fontweight="bold",
            fontsize=11,
            loc="left",
        )

        # Remove all per-subplot legends so nothing overlaps N or "Sample mean"
        if ax_scatter.get_legend():
            ax_scatter.get_legend().remove()
        if ax_dist.get_legend():
            ax_dist.get_legend().remove()

        # Keep x-axis labels only on the last populated row
        if idx < n - 1:
            ax_scatter.set_xlabel("")
            ax_dist.set_xlabel("")

    # Single shared legend centered above the grid
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="green",
               markeredgecolor="black", alpha=0.5, markersize=5, label="Seeds"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="deeppink",
               markeredgecolor="black", markersize=7, label="Parent Tree (0, 0)"),
        Line2D([0], [0], color="red", linewidth=2, alpha=0.75, label="Theoretical Mean Radius"),
        Patch(facecolor="steelblue", edgecolor="white", alpha=0.6, label="Simulated Density"),
        Line2D([0], [0], color="red", linewidth=2, linestyle="--", label="Theoretical Exp PDF"),
        Line2D([0], [0], color="black", linewidth=2, linestyle=":", label="Sample Mean"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        fontsize=9,
    )

    return fig


# region Forest simulation

# Marker diameter as a fraction of the cell edge: fixed size, or growing with height class k.
FOREST_FIXED_MARKER_FRACTION = 0.6
FOREST_MARKER_FRACTION_BASE = 0.3
FOREST_MARKER_FRACTION_PER_HEIGHT_CLASS = 0.09


def _forest_frame_arrays(
    snapshot: ForestSnapshot,
    size_by_height: bool,
    cell_points: float,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Offsets, colours and marker areas (pt²) of one snapshot, sorted so taller trees are drawn last."""

    trees = sorted(snapshot.trees, key=lambda tree: tree.height_class)

    offsets = np.array([[tree.x, tree.y] for tree in trees], dtype=float).reshape(-1, 2)
    colors = [get_species_color(tree.species) for tree in trees]

    if size_by_height:
        fractions = np.array([
            FOREST_MARKER_FRACTION_BASE + FOREST_MARKER_FRACTION_PER_HEIGHT_CLASS * tree.height_class
            for tree in trees
        ])
    else:
        fractions = np.full(len(trees), FOREST_FIXED_MARKER_FRACTION)

    sizes = (np.minimum(fractions, 1.0) * cell_points) ** 2
    return offsets, colors, sizes


def _validate_forest_animation_args(history: Sequence[ForestSnapshot], year_step: int) -> None:
    if not history:
        raise ValueError("Forest history cannot be empty.")
    if not (isinstance(year_step, int) and not isinstance(year_step, bool) and year_step >= 1):
        raise ValueError("'year_step' must be a positive integer.")


FOREST_FIGSIZE = (9.0, 7.0)
FOREST_WITH_SHARES_FIGSIZE = (16.0, 7.0)


def _new_forest_axes(
    rows: int,
    cols: int,
    cell_size: float,
    legend_handles: Sequence,
    legend_title: str,
    figsize: tuple[float, float] | None,
    show_cell_grid: bool,
    with_shares: bool = False,
) -> tuple[plt.Figure, plt.Axes, plt.Axes | None]:  # type: ignore
    """Figure with square map axes spanning the grid in metres and room for a title.

    With `with_shares`, a second axes for the species-share panel is placed to the right of the
    map and the species legend goes to the right of that panel; otherwise the legend sits right of
    the map. Returns ``(fig, map_ax, share_ax_or_None)``.
    """

    if with_shares:
        fig = plt.figure(figsize=figsize or FOREST_WITH_SHARES_FIGSIZE, facecolor="#FFFFFF")
        # Fixed rectangles [left, bottom, width, height]; the map shrinks to a square inside its box.
        ax = fig.add_axes((0.03, 0.07, 0.45, 0.86))
        share_ax = fig.add_axes((0.54, 0.12, 0.31, 0.76))
    else:
        fig, ax = plt.subplots(figsize=figsize or FOREST_FIGSIZE, facecolor="#FFFFFF")
        share_ax = None

    width, height = cols * cell_size, rows * cell_size
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")

    if show_cell_grid:
        ax.set_xticks(np.arange(0, width + cell_size / 2, cell_size))
        ax.set_yticks(np.arange(0, height + cell_size / 2, cell_size))
        ax.grid(True, color="#DDDDDD", linewidth=0.5)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    ax.set_xlabel(f"East [m] (0–{width:.0f})")
    ax.set_ylabel(f"North [m] (0–{height:.0f})")

    (share_ax or ax).legend(
        handles=list(legend_handles),
        title=legend_title,
        loc="upper left",
        bbox_to_anchor=(1.02 if with_shares else 1.01, 1.0),
        frameon=False,
    )
    if not with_shares:
        # Fixed margins (not tight_layout): leave room for the title above and the legend on the right.
        fig.subplots_adjust(left=0.06, right=0.80, top=0.93, bottom=0.06)
    return fig, ax, share_ax


def _draw_species_share_panel(
    ax: plt.Axes,  # type: ignore
    years: np.ndarray,
    shares: np.ndarray,
    species_names: Sequence[str],
    title: str = "Species composition",
    show_xlabel: bool = True,
    show_ylabel: bool = True,
):
    """Stacked species shares over the whole run, revealed up to the current year.

    The full curve is drawn once (from every year of `history`, so it stays smooth when frames
    skip years); a white cover hides the years after the current one and a line marks the
    current year. Returns ``show_until(year) -> artists`` for the animation update.
    """

    start = years[0]
    end = years[-1] if years[-1] > start else start + 1

    ax.stackplot(
        years, shares,
        colors=[get_species_color(name) for name in species_names],
        linewidth=0,
    )
    ax.set_xlim(start, end)
    ax.set_ylim(0, 100)
    if show_xlabel:
        ax.set_xlabel("Year")
    if show_ylabel:
        ax.set_ylabel("Share of trees [%]")
    ax.set_title(title)
    ax.margins(0)

    # zorder 2: above the stacked areas (1), below the axes spines (2.5) so the frame stays visible.
    cover = patches.Rectangle((start, 0), end - start, 100, facecolor="white", edgecolor="none", zorder=2)
    ax.add_patch(cover)
    cursor = ax.axvline(start, color="black", linewidth=1, zorder=4)

    def show_until(year: float):
        cover.set_x(year)
        cover.set_width(max(0.0, end - year))
        cursor.set_xdata([year, year])
        return cover, cursor

    return show_until


def animate_forest(
    history: Sequence[ForestSnapshot],
    rows: int,
    cols: int,
    cell_size: float,
    species_names: Sequence[str],
    year_step: int = 1,
    size_by_height: bool = True,
    interval_ms: int = 100,
    figsize: tuple[float, float] | None = None,
    show_species_shares: bool = False,
) -> FuncAnimation:
    """Animate the forest history as a scatter plot of trees (e.g. to save as a GIF).

    With `show_species_shares`, a stacked species-composition panel is drawn next to the map.

    Taller trees are drawn on top of shorter ones regardless of species. Marker diameters are
    expressed relative to the cell edge, so the picture looks the same for any grid size.
    Only every `year_step`-th year is drawn (the final year is always kept).
    Best for small grids; for large grids use `animate_forest_heatmap`.
    """

    _validate_forest_animation_args(history, year_step)
    frames = thin_forest_history(history, year_step)

    fig, ax, share_ax = _new_forest_axes(
        rows, cols, cell_size,
        legend_handles=[
            Line2D([], [], marker="o", linestyle="", markersize=8,
                   markerfacecolor=get_species_color(name), markeredgecolor="white", label=name)
            for name in species_names
        ],
        legend_title="Species",
        figsize=figsize,
        show_cell_grid=True,
        with_shares=show_species_shares,
    )
    if share_ax:
        years, shares = species_share_series(history, species_names)
        show_shares_until = _draw_species_share_panel(share_ax, years, shares, species_names)
    else:
        show_shares_until = None

    # Cell edge in points, measured after layout so marker sizes match the drawn grid.
    fig.canvas.draw()
    cell_points = ax.get_window_extent().width / cols * 72.0 / fig.dpi

    scatter = ax.scatter([], [], s=[], edgecolors="white", linewidths=0.4, alpha=0.9)
    title = ax.set_title("")

    def update(frame_index: int):
        snapshot = frames[frame_index]
        offsets, colors, sizes = _forest_frame_arrays(snapshot, size_by_height, cell_points)
        scatter.set_offsets(offsets)
        scatter.set_facecolors(colors) # type: ignore
        scatter.set_sizes(sizes)
        title.set_text(f"Year {snapshot.year} | {snapshot.population} trees")
        share_artists = show_shares_until(snapshot.year) if show_shares_until else ()
        return scatter, title, *share_artists

    update(0)
    return FuncAnimation(fig, update, frames=len(frames), interval=interval_ms, blit=False)


def animate_forest_heatmap(
    history: Sequence[ForestSnapshot],
    rows: int,
    cols: int,
    cell_size: float,
    species_names: Sequence[str],
    max_height_classes: Sequence[int] | None = None,
    year_step: int = 1,
    interval_ms: int = 100,
    figsize: tuple[float, float] | None = None,
    show_species_shares: bool = False,
) -> FuncAnimation:
    """Animate the forest history as a heatmap: every occupied cell is a filled square.

    With `show_species_shares`, a stacked species-composition panel is drawn next to the map.

    Cells take their tree's species colour; with `max_height_classes` (one K per species, aligned
    with `species_names`), shorter trees are drawn lighter (see `forest_heatmap_rgb`). Empty cells
    are white. Suited to large grids, where scatter markers become too small to see.
    Only every `year_step`-th year is drawn (the final year is always kept).
    """

    _validate_forest_animation_args(history, year_step)
    frames = thin_forest_history(history, year_step)

    shade_by_height = max_height_classes is not None
    fig, ax, share_ax = _new_forest_axes(
        rows, cols, cell_size,
        legend_handles=[
            Patch(facecolor=get_species_color(name), edgecolor="none", label=name)
            for name in species_names
        ],
        legend_title="Species\n(lighter = shorter)" if shade_by_height else "Species",
        figsize=figsize,
        show_cell_grid=False,
        with_shares=show_species_shares,
    )
    if share_ax:
        years, shares = species_share_series(history, species_names)
        show_shares_until = _draw_species_share_panel(share_ax, years, shares, species_names)
    else:
        show_shares_until = None

    def frame_rgb(snapshot: ForestSnapshot) -> np.ndarray:
        species_grid, height_grid = forest_snapshot_grids(snapshot, rows, cols, cell_size, species_names)
        return forest_heatmap_rgb(species_grid, height_grid, species_names, max_height_classes)

    # Row 0 is the southern edge (y = 0), so draw with origin="lower"; "nearest" keeps cells crisp.
    image = ax.imshow(
        frame_rgb(frames[0]),
        origin="lower",
        extent=(0, cols * cell_size, 0, rows * cell_size),
        interpolation="nearest",
    )
    title = ax.set_title("")

    def update(frame_index: int):
        snapshot = frames[frame_index]
        image.set_data(frame_rgb(snapshot))
        title.set_text(f"Year {snapshot.year} | {snapshot.population} trees")
        share_artists = show_shares_until(snapshot.year) if show_shares_until else ()
        return image, title, *share_artists

    update(0)
    return FuncAnimation(fig, update, frames=len(frames), interval=interval_ms, blit=False)


def animate_forest_three_part(
    history: Sequence[ForestSnapshot],
    rows: int,
    cols: int,
    cell_size: float,
    species_names: Sequence[str],
    configs: Mapping[str, SpeciesConfig],
    year_step: int = 1,
    interval_ms: int = 100,
    shade_by_height: bool = True,
) -> FuncAnimation:
    """Large 3-part animated layout:
    - Left (full height): Forest heatmap
    - Top-Right:          Overall species composition
    - Bottom-Right:       3x3 quadrant/compass composition
    """
    _validate_forest_animation_args(history, year_step)
    frames = thin_forest_history(history, year_step)

    max_height_classes = (
        [configs[name].maximal_height_class for name in species_names]
        if shade_by_height
        else None
    )
    years, overall_shares = species_share_series(history, species_names)
    _, sector_shares = sector_share_series(history, rows, cols, cell_size, species_names)

    fig = plt.figure(figsize=(16.5, 9.5), facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.35, 1.0],
        height_ratios=[1.0, 1.35],
        wspace=0.18,
        hspace=0.26,
    )

    ax_map = fig.add_subplot(gs[:, 0])
    ax_overall = fig.add_subplot(gs[0, 1])
    sector_gs = gs[1, 1].subgridspec(3, 3, wspace=0.12, hspace=0.26)

    def frame_rgb(snapshot: ForestSnapshot) -> np.ndarray:
        species_grid, height_grid = forest_snapshot_grids(snapshot, rows, cols, cell_size, species_names)
        return forest_heatmap_rgb(
            species_grid,
            height_grid,
            species_names,
            max_height_classes,
            empty_rgb=(0.93, 0.93, 0.93),
        )

    im_map = ax_map.imshow(
        frame_rgb(frames[0]),
        origin="lower",
        extent=(0, cols * cell_size, 0, rows * cell_size),
        interpolation="nearest",
    )
    ax_map.set_xlabel(f"East [m] (0–{cols * cell_size:.0f})", fontsize=10)
    ax_map.set_ylabel(f"North [m] (0–{rows * cell_size:.0f})", fontsize=10)
    title_map = ax_map.set_title("", fontsize=12, fontweight="bold")

    share_updaters = [
        _draw_species_share_panel(ax_overall, years, overall_shares, species_names)
    ]
    ax_overall.title.set_fontsize(11)
    ax_overall.title.set_fontweight("bold")

    sector_labels = (("NW", "N", "NE"), ("W", "Center", "E"), ("SW", "S", "SE"))
    for r in range(3):
        for c in range(3):
            ax_s = fig.add_subplot(sector_gs[r, c])
            share_updaters.append(
                _draw_species_share_panel(
                    ax_s,
                    years,
                    sector_shares[r, c],
                    species_names,
                    title=sector_labels[r][c],
                    show_xlabel=False,
                    show_ylabel=False,
                )
            )
            ax_s.title.set_fontsize(8.5)
            ax_s.title.set_fontweight("bold")
            if c > 0:
                ax_s.set_yticklabels([])
            else:
                ax_s.tick_params(axis="y", labelsize=7)
            if r < 2:
                ax_s.set_xticklabels([])
            else:
                ax_s.tick_params(axis="x", labelsize=7)

    fig.legend(
        handles=[
            Patch(facecolor=get_species_color(name), edgecolor="none", label=name)
            for name in species_names
        ],
        title="Species\n(lighter = shorter)" if shade_by_height else "Species",
        loc="center left",
        bbox_to_anchor=(0.885, 0.5),
        fontsize=9,
        title_fontsize=9.5,
        frameon=False,
    )
    fig.subplots_adjust(left=0.05, right=0.875, top=0.94, bottom=0.07)

    def update(frame_index: int):
        snapshot = frames[frame_index]
        im_map.set_data(frame_rgb(snapshot))
        title_map.set_text(f"Year {snapshot.year} | {snapshot.population} trees")
        share_artists = [artist for show_until in share_updaters for artist in show_until(snapshot.year)]
        return im_map, title_map, *share_artists

    update(0)
    return FuncAnimation(fig, update, frames=len(frames), interval=interval_ms, blit=False)

def plot_species_snapshots(
    df: pd.DataFrame,
    species_name: str,
    years: Sequence[int],
    rows: int,
    cols: int,
) -> plt.Figure:
    """Plot spatial presence of the specified species (green) vs. other species (grey) and empty cells (white)."""
    df_tagged = df.assign(is_target=np.where(df["species"] == species_name, 1, -1))

    fig, axes = plt.subplots(
        1,
        len(years),
        figsize=(10 * len(years) + 0.8, 10),
        squeeze=False,
        constrained_layout=True,
    )
    cbar_ax = fig.add_axes((1.01, 0.2, 0.015, 0.6))

    # Index 0 (-1): grey, Index 1 (+1): green, NaN: white
    cmap = ListedColormap(["#A6A6A6", "#2E8B57"])
    cmap.set_bad("#FFFFFF")
    norm = BoundaryNorm([-2, 0, 2], ncolors=2)

    for idx, (ax, year) in enumerate(zip(axes[0], years, strict=True)):
        grid = (
            df_tagged[df_tagged["year"] == year]
            .pivot(index="y_cell", columns="x_cell", values="is_target")
            .reindex(index=range(rows), columns=range(cols))
        )

        sns.heatmap(
            grid,
            ax=ax,
            cmap=cmap,
            norm=norm,
            square=True,
            cbar=idx == len(years) - 1,
            cbar_ax=cbar_ax if idx == len(years) - 1 else None,
            cbar_kws={"ticks": [-1, 1]} if idx == len(years) - 1 else {},
            xticklabels=False,
            yticklabels=False,
        )
        ax.invert_yaxis()
        ax.set_title(f"Year {year}", fontweight="bold")
        ax.set_xlabel("East →")
        ax.set_ylabel("North ↑" if idx == 0 else "")

        # Keep frame borders visible so white empty cells don't blend into the background
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#CCCCCC")
            spine.set_linewidth(0.8)

    cbar_ax.set_yticklabels(["Other", "Target"])
    return fig
# endregion