"""Explore the historical table: summaries, flags, histograms and a pixel map.

Always look at the data before modelling: this is how Aspect (circular) and
flowacc (1 to 56 million) were caught. Rerun after every update of the
colleague's file:

    pixi run explore

Reads the copy named in configs/data.yaml, once checked against the source
(source.py). Unlike read_pixel_table it reads every column as the file has
it (Aspect in degrees, not as its two components) and counts missing values
instead of refusing them: the point is to see the file, problems included.

Writes to runs/explore_data/, replaced on every run (it describes one
version of the file):

  data_file.txt         which version of the file this describes
  summary.txt           the findings in a few lines (also printed)
  columns.csv           one row per column: missing values, range,
                        percentiles, skewness, most common value, flags
  correlated_pairs.csv  pairs of predictors with |r| >= 0.95
  histograms_<n>.png    one panel per numeric column, 20 to a page
  pixels_map.png        which cells of the grid have a row, and which of
                        those rows have a missing value

The flags only point at what is worth a look; a person decides what to do
(a log before scaling, a code to recode, a predictor to drop).
"""

import shutil

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")   # draw to files only, no window (works without a screen)
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from edf_dnn.data.grid import ASPECT_COMPONENTS, ASPECT_SOURCES, cell_ids_from_xy, transformed_from  # noqa: E402
from edf_dnn.data.source import REPO_ROOT, describe_file, historical_table_path, load_data_config  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "runs" / "explore_data"

# Thresholds for "worth a look", not rules
SKEWNESS_LIMIT = 2         # |skewness| above this: a long tail. Min-max scaling then squashes most
                           # pixels into a corner of 0-1; a log first? (flowacc)
SPIKE_SHARE = 0.05         # one value held by more than 5% of the pixels: a code (ysb's 100,
                           # Aspect's 90 for flat cells), a floor (0%), or a real peak
CORRELATION_LIMIT = 0.95   # |r| at or above this: two predictors carry nearly the same information

# Columns that are identifiers or positions, not measurements: no histogram
NOT_MEASUREMENTS = ["PointID", "x", "y"]
PANELS_PER_PAGE = 20


# ---------------------------------------------------------------------------
# Summaries and flags
# ---------------------------------------------------------------------------
def summarise_columns(table):
    """One row per column: missing values, range, percentiles, skewness and most common value.

    Like summary() in R, with a few more numbers. Text columns (NA_L3NAME, before 2026-12-23)
    get only the missing values, the number of different values and the
    most common one.
    """
    rows = []
    for name in table.columns:
        values = table[name]
        present = values.dropna()
        counts = present.value_counts()   # like table() in R, most common first
        row = {"column": name, "missing": int(values.isna().sum()),
               "unique_values": len(counts),
               "most_common": counts.index[0] if len(counts) else None,
               "most_common_share": counts.iloc[0] / len(present) if len(counts) else np.nan}
        if pd.api.types.is_numeric_dtype(values):
            percentiles = present.quantile([0.01, 0.5, 0.99])
            row.update({"min": present.min(), "p01": percentiles[0.01], "median": percentiles[0.5],
                        "p99": percentiles[0.99], "max": present.max(), "mean": present.mean(),
                        "sd": present.std(), "skewness": present.skew()})
        rows.append(row)
    order = ["column", "missing", "min", "p01", "median", "p99", "max", "mean", "sd", "skewness",
             "unique_values", "most_common", "most_common_share"]
    return pd.DataFrame(rows, columns=order)


def flags_of(column):
    """What about one column (a row of summarise_columns) is worth a look: a list, empty if nothing."""
    flags = []
    if column["missing"] > 0:
        flags.append("missing values")
    if column["unique_values"] == 1:
        flags.append("constant")
    # Comparisons with NaN (text columns have no skewness) are False: no flag
    if abs(column["skewness"]) > SKEWNESS_LIMIT:
        flags.append("skewed")
    # More than two values: a 0/1 column has a "spike" by nature
    if column["unique_values"] > 2 and column["most_common_share"] > SPIKE_SHARE:
        flags.append("spike")
    # A value beyond the 1-99% range by more than that range's width. Not
    # when the width is 0 (99% of pixels at one value): "spike" covers that
    width = column["p99"] - column["p01"]
    if width > 0 and (column["max"] - column["p99"] > width or column["p01"] - column["min"] > width):
        flags.append("far outliers")
    return flags


def flag_columns(summary):
    """The summary with a `flags` column: what is worth a look in each column ('' if nothing)."""
    return summary.assign(flags=["; ".join(flags_of(row)) for _, row in summary.iterrows()])


def correlated_pairs(table, columns, limit=CORRELATION_LIMIT):
    """Pairs of columns with |Pearson r| >= limit, strongest first: cor() in R, keeping the high pairs."""
    values = table[columns].dropna().to_numpy(dtype="float64")
    # A constant column has no correlation (0 / 0): NaN, quietly, never kept
    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.corrcoef(values, rowvar=False)   # columns x columns
    first, second = np.triu_indices(len(columns), k=1)       # each pair once, like upper.tri()
    r = correlations[first, second]
    keep = np.abs(r) >= limit
    names = np.array(columns)
    pairs = pd.DataFrame({"first": names[first[keep]], "second": names[second[keep]], "r": r[keep]})
    return pairs.iloc[np.argsort(-np.abs(pairs["r"].to_numpy()), kind="stable")].reset_index(drop=True)


def compare_with_config(file_columns, data):
    """Columns data.yaml asks for that the file lacks, and file columns data.yaml doesn't use.

    Returns (missing, unused). The names are the file's: as read_pixel_table
    reads them, Aspect and slope_min stand in for aspect_east and
    aspect_north, and a transformed variable's source column for it
    (flowacc_mean for flowacc_mean_log10).
    """
    wanted = ["x", "y", *data["carry_along"], data["target"], *data["variables"]]
    if any(name in ASPECT_COMPONENTS for name in wanted):
        wanted = [name for name in wanted if name not in ASPECT_COMPONENTS] + ASPECT_SOURCES
    wanted = [transformed_from(name)[0] if transformed_from(name) else name for name in wanted]
    missing = [name for name in dict.fromkeys(wanted) if name not in file_columns]
    unused = [name for name in file_columns if name not in wanted]
    return missing, unused


def pixel_states(table, grid):
    """Each grid cell's state as a (rows, columns) array: 0 no row, 1 a complete row, 2 a row with a missing value."""
    cell_ids = cell_ids_from_xy(table["x"], table["y"], grid)
    states = np.zeros(grid["n_rows"] * grid["n_columns"], dtype=np.uint8)
    states[cell_ids - 1] = np.where(table.isna().any(axis=1), 2, 1)
    # Unflattened row by row, like matrix(..., byrow = TRUE): the grid's cell order
    return states.reshape(grid["n_rows"], grid["n_columns"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_histograms(table, summary, output_dir, unused=()):
    """One histogram per numeric column, 20 to a page, each titled with its flags. Returns the files.

    Title colours: black, nothing flagged; orange, flagged (worth a look,
    see flags_of); red, with grey bars, a column of the file that data.yaml
    doesn't use (`unused`, from compare_with_config), shown for reference.
    The title says which in words too, so the colour is never the only cue.
    """
    flags = summary.set_index("column")["flags"]
    columns = [name for name in table.columns
               if pd.api.types.is_numeric_dtype(table[name]) and name not in NOT_MEASUREMENTS]
    paths = []
    for page, start in enumerate(range(0, len(columns), PANELS_PER_PAGE), start=1):
        figure, axes_grid = plt.subplots(5, 4, figsize=(16, 17))
        for axes, name in zip(axes_grid.flat, columns[start:start + PANELS_PER_PAGE]):
            if name in unused:
                bar_colour, title, title_colour = "#9c9c9c", f"{name}\nnot used by data.yaml", "#c62828"
            elif flags[name]:
                bar_colour, title, title_colour = "#2a78c9", f"{name}\n{flags[name]}", "#b35900"
            else:
                bar_colour, title, title_colour = "#2a78c9", name, "#111111"
            axes.hist(table[name].dropna(), bins=50, color=bar_colour)
            axes.set_title(title, fontsize=9, color=title_colour)
            axes.tick_params(labelsize=7)
            axes.ticklabel_format(axis="y", style="sci", scilimits=(0, 3))
        for axes in axes_grid.flat[len(columns[start:start + PANELS_PER_PAGE]):]:
            axes.set_visible(False)   # empty panels on the last page
        figure.suptitle(f"Pixels per value, page {page} (titles: orange = flagged, see columns.csv; "
                        f"red with grey bars = not used by data.yaml)",
                        fontsize=12)
        figure.tight_layout()
        path = output_dir / f"histograms_{page}.png"
        figure.savefig(path, dpi=90)
        plt.close(figure)
        paths.append(path)
    return paths


def plot_pixel_map(states, output_path):
    """Map of the grid: cells without a row, with a complete row, and with a row that has a missing value."""
    colours = ["#ffffff", "#4a4a4a", "#e05a00"]
    figure, axes = plt.subplots(figsize=(11, 11))
    axes.imshow(states, cmap=ListedColormap(colours), vmin=0, vmax=2, interpolation="nearest")
    counts = np.bincount(states.ravel(), minlength=3)
    labels = [f"no row: {counts[0]:,} cells", f"a complete row: {counts[1]:,}",
              f"a row with a missing value: {counts[2]:,}"]
    axes.legend(handles=[Patch(facecolor=colour, edgecolor="#999999", label=label)
                         for colour, label in zip(colours, labels)], loc="lower left")
    axes.set_title("Cells of the grid in data.yaml (rows and columns)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=100)
    plt.close(figure)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
def describe_labels(table, target):
    """The label in a few lines: burned share, and prop_burned's split around 0.5."""
    lines = [f"{target} = 1 in {table[target].mean():.1%} of pixels"]
    if "prop_burned" in table:
        burned = table["prop_burned"]
        lines.append(f"prop_burned: 0 in {(burned == 0).mean():.1%}; above 0 up to 0.5 in "
                     f"{((burned > 0) & (burned <= 0.5)).mean():.1%} (partly burned, counted unburned); "
                     f"above 0.5 in {(burned > 0.5).mean():.1%}")
    return lines


def main():
    data = load_data_config()
    path = historical_table_path(data)   # stops here if the copy differs from the source

    # Replaced on every run: it describes one version of the file
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    (OUTPUT_DIR / "data_file.txt").write_text(f"file: {path}\n{describe_file(path)}\n")

    print(f"Reading {path} ...", flush=True)
    table = pd.read_csv(path, engine="pyarrow")   # every column, as the file has it
    lines = [f"Explored: {path} ({describe_file(path)})",
             f"Rows (pixels): {len(table):,}; columns: {table.shape[1]}"]

    missing, unused = compare_with_config(list(table.columns), data)
    lines.append(f"Listed in data.yaml but not in the file: {missing or 'none'}")
    lines.append(f"In the file but not used by data.yaml: {unused or 'none'}")

    print("Summarising each column ...", flush=True)
    summary = flag_columns(summarise_columns(table))
    summary.to_csv(OUTPUT_DIR / "columns.csv", index=False)
    with_missing = summary[summary["missing"] > 0]
    lines.append("Missing values: " + (", ".join(f"{row.column} {row.missing:,}"
                                                  for row in with_missing.itertuples()) or "none"))

    # Where the rows are on the grid. Points that don't fit it are reported,
    # not raised: the rest of the report is still worth having
    try:
        states = pixel_states(table, data["grid"])
        plot_pixel_map(states, OUTPUT_DIR / "pixels_map.png")
        counts = np.bincount(states.ravel(), minlength=3)
        lines.append(f"Grid: {counts[1] + counts[2]:,} cells with a row ({counts[2]:,} of them with a "
                     f"missing value), {counts[0]:,} without (pixels_map.png)")
    except ValueError as error:
        lines.append(f"Grid: the points don't fit the grid in data.yaml: {error}")

    lines += describe_labels(table, data["target"])

    lines.append("Flagged columns (details in columns.csv):")
    for flag in ["missing values", "constant", "skewed", "spike", "far outliers"]:
        names = [row.column for row in summary.itertuples() if flag in row.flags.split("; ")]
        lines.append(f"  {flag} ({len(names)}): {', '.join(names) or '-'}")

    print("Correlations ...", flush=True)
    predictors = [name for name in data["variables"] if name in table.columns]
    pairs = correlated_pairs(table, predictors)
    pairs.to_csv(OUTPUT_DIR / "correlated_pairs.csv", index=False)
    strongest = ", ".join(f"{row.first} ~ {row.second} ({row.r:.3f})" for row in pairs.head(5).itertuples())
    lines.append(f"Predictor pairs with |r| >= {CORRELATION_LIMIT}: {len(pairs)} of "
                 f"{len(predictors) * (len(predictors) - 1) // 2}; the strongest: {strongest or '-'}")

    print("Histograms ...", flush=True)
    pages = plot_histograms(table, summary, OUTPUT_DIR, unused)
    lines.append(f"Histograms: {len(pages)} pages (histograms_1.png ...)")

    report = "\n".join(lines)
    (OUTPUT_DIR / "summary.txt").write_text(report + "\n")
    print("\n" + report)
    print(f"\nEverything in {OUTPUT_DIR}")


if __name__ == "__main__":
    # Runs only as a command (pixi run explore), not when imported, e.g. by the tests
    main()
