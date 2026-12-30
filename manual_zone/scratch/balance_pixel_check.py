"""Balanced against unbalanced training, pixel by pixel (2026-12-30).

The colleague's questions: dropping balancing (and with it the correction)
left the domain-level scores the same, but does it change individual
pixels' probabilities, or the map's patterns? And do the unbalanced
networks' probabilities settle around the real burned share, as a random
forest's or XGBoost's do when trained unbalanced?

Two pairs of runs differ only in balancing (same setting, folds and seeds):
FeedforwardTwo (mlp_two_layer, mlp_two_layer_unbalanced) and PatchCNN
(cnn_patch, cnn_patch_unbalanced).

Every pool pixel's prediction comes from the models that never trained on
it: in each repeat, the round whose validation fold holds it (out-of-fold
predictions, as report/runs.py's out_of_fold_predictions). Within a round
the starts are averaged, and a balanced run is corrected with that round's
training share (undo_downsampling); then the 3 repeats are averaged. So
each pixel gets 15 models (3 repeats x 5 starts). The test set is not read.

The noise floor: two ensembles of the same recipe differ too, because every
start is a lottery. So each run is also split into halves, starts 1-2
against starts 3-4 (6 models per pixel each):
- balanced against balanced, and unbalanced against unbalanced: how far
  two ensembles of one recipe land apart;
- balanced 1-2 against unbalanced 3-4, and the reverse: how far the two
  recipes land apart at the same size. Crossed, because start k of both
  runs begins from the same weights (seed 1984 + k - 1).
If the recipes differ by no more than one recipe differs from itself,
balancing doesn't change the pixels beyond the luck of the starts.

Whether a run was balanced comes from the config it saved in its run
folder, not from configs/experiments/, which now says `balance: false` for
the MLPs whose old balanced runs are still in runs/.

balancing_part (below) splits the 15-model ensembles' per-pixel difference
into what the starts' luck alone would give and what is left: balancing's
own effect.

caught_by_round asks whether either recipe catches more burned pixels:
per round (5 starts averaged), flag the top 5%, as many pixels as burned,
or the top 30%, and count the burned pixels among them.

Writes runs/scratch_balance_pixels/: levels.csv, agreement.csv,
balancing_part.csv, difference_by_band.csv, caught_by_round.csv, distributions.png,
difference_histograms.png, and per model maps_probability_<model>.png and
maps_difference_<model>.png (three differences of 6 models against 6: the
recipe, and luck alone for each recipe).

Run: pixi run python manual_zone/scratch/balance_pixel_check.py   (CPU, a few minutes)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

from edf_dnn.data.source import REPO_ROOT
from edf_dnn.report import figures
from edf_dnn.report.runs import calibration_table, training_burned_shares
from edf_dnn.train.calibration import undo_downsampling
from edf_dnn.train.run import downsamples

RUNS = REPO_ROOT / "runs"
OUTPUT = RUNS / "scratch_balance_pixels"
PAIRS = {"FeedforwardTwo": ("mlp_two_layer", "mlp_two_layer_unbalanced"),
         "PatchCNN": ("cnn_patch", "cnn_patch_unbalanced")}
ALL_STARTS, HALF_A, HALF_B = (1, 2, 3, 4, 5), (1, 2), (3, 4)
FLAG_SHARES = (0.05, "burned", 0.30)    # flag the top 5%, as many as burned, the top 30%


def saved_config(name):
    """The config a run saved when it started: how it was really trained."""
    with open(RUNS / name / "config.yaml") as file:
        return yaml.safe_load(file)


def read_run(name):
    """A run's validation predictions (every start), its rounds' training shares, and whether it was balanced."""
    downsampled = downsamples(saved_config(name)["experiment"])
    predictions = pd.read_parquet(RUNS / name / "ensemble_predictions.parquet")
    return predictions, training_burned_shares(RUNS / name), downsampled


def round_ensembles(predictions, starts):
    """Each round's validation pixels, the given starts averaged pixel by pixel: repeat, fold, cell_id, label, as_trained.

    A round's ensemble: each pixel is in one round per repeat.
    """
    chosen = predictions[predictions["start"].isin(starts)]
    return chosen.groupby(["repeat", "fold", "cell_id"], as_index=False).agg(
        label=("label", "first"), as_trained=("probability", "mean"))


def out_of_fold(rounds, shares, downsampled):
    """Each pool pixel's probability from its rounds' ensembles, averaged over the 3 repeats: as trained and corrected.

    Like out_of_fold_predictions in report/runs.py: within a round the
    starts are averaged first (round_ensembles), then corrected with that
    round's training share. Indexed by cell_id: label, as_trained, corrected.
    """
    rounds = rounds.merge(shares, on=["repeat", "fold"])
    as_trained = rounds["as_trained"].to_numpy(dtype=float)
    rounds["corrected"] = (undo_downsampling(as_trained, rounds["training_burned_share"].to_numpy())
                           if downsampled else as_trained)
    # The pixel's 3 out-of-fold predictions (one per repeat), averaged, like rowMeans() over the repeats
    return rounds.groupby("cell_id").agg(label=("label", "first"), as_trained=("as_trained", "mean"),
                                         corrected=("corrected", "mean"))


def flagged_top(probabilities, n_flagged):
    """True for the n_flagged pixels with the highest probabilities: a yes/no map flagging that many."""
    flagged = np.zeros(len(probabilities), dtype=bool)
    flagged[np.argpartition(-probabilities, n_flagged)[:n_flagged]] = True
    return flagged


def agreement(first, second, labels):
    """How far two sets of per-pixel probabilities (aligned arrays) lie apart.

    flagged_by_both: flag as many pixels as burned on each map (the report's
    "as many as burned" rule); the share of one map's flagged pixels that
    the other flags too. 1 means the same pixels.
    """
    difference = second - first
    n_flagged = int(round(labels.mean() * len(labels)))
    return {
        "mean_difference": difference.mean(),
        # Root mean square: the typical size of a pixel's difference, sign ignored (sqrt(mean(d^2)) in R)
        "rms_difference": np.sqrt(np.mean(difference ** 2)),
        "correlation": np.corrcoef(first, second)[0, 1],
        # Rank correlation: do they order the pixels the same way? (what ROC AUC rests on)
        "rank_correlation": spearmanr(first, second).statistic,
        "median_abs_difference": np.median(np.abs(difference)),
        "abs_difference_95th_percentile": np.quantile(np.abs(difference), 0.95),
        "share_differing_over_0.05": np.mean(np.abs(difference) > 0.05),
        "share_differing_over_0.10": np.mean(np.abs(difference) > 0.10),
        "flagged_by_both": (flagged_top(first, n_flagged) & flagged_top(second, n_flagged)).sum() / n_flagged,
    }


def levels(pixels, model, recipe):
    """The probability level over the domain: the colleague's question of settling at the burned share."""
    row = {"model": model, "recipe": recipe, "burned_share": pixels["label"].mean()}
    for column in ("as_trained", "corrected"):
        row[f"mean_{column}"] = pixels[column].mean()
        for quantile in (0.1, 0.5, 0.9, 0.99):
            row[f"{column}_q{round(quantile * 100)}"] = pixels[column].quantile(quantile)
    return row


def balancing_part(scores):
    """How much of the 15-model per-pixel difference is balancing, once the starts' luck is taken out.

    A pixel's mean over n starts varies from start to start with variance
    sigma^2 / n. Two halves of 2 starts per round (6 models per pixel)
    differ with mean square 2 sigma^2 / 6, so sigma^2 = 3 x that, per
    recipe. Without any effect of balancing, the two 15-model ensembles
    would differ by luck alone, with mean square sigma_balanced^2 / 15 +
    sigma_unbalanced^2 / 15. What the observed mean square has beyond that
    is balancing's own part (like splitting a variance into components).
    The crossed 6-model halves give a second estimate of the same thing.
    """
    luck_balanced = 3 * scores["balanced vs balanced (starts 1-2 vs 3-4), 6 each"]["rms_difference"] ** 2
    luck_unbalanced = 3 * scores["unbalanced vs unbalanced (starts 1-2 vs 3-4), 6 each"]["rms_difference"] ** 2
    full = scores["balanced vs unbalanced, 15 models each"]["rms_difference"] ** 2
    crossed = np.mean([scores[key]["rms_difference"] ** 2 for key in
                       ("balanced 1-2 vs unbalanced 3-4, 6 each", "unbalanced 1-2 vs balanced 3-4, 6 each")])
    luck_full, luck_crossed = (luck_balanced + luck_unbalanced) / 15, (luck_balanced + luck_unbalanced) / 6
    return {"rms_difference_15_models": np.sqrt(full),
            "rms_expected_from_luck_alone": np.sqrt(luck_full),
            "rms_balancing_part": np.sqrt(max(full - luck_full, 0)),
            "rms_balancing_part_from_6_model_halves": np.sqrt(max(crossed - luck_crossed, 0))}


def difference_by_band(balanced, unbalanced):
    """Where the recipes differ: the mean of unbalanced minus balanced in tenths of the balanced probability."""
    bands = pd.qcut(balanced, 10)
    return (pd.DataFrame({"band": bands, "balanced": balanced, "difference": unbalanced - balanced})
            .groupby("band", observed=True)
            .agg(balanced_mean=("balanced", "mean"), mean_difference=("difference", "mean"),
                 pixels=("difference", "size")).reset_index())


def draw_distributions(results):
    """Per model: the probabilities' spread, balanced against unbalanced pixel by pixel, and reliability."""
    figure, axes = plt.subplots(len(results), 3, figsize=(11.5, 3.4 * len(results)), layout="constrained")
    ramp = LinearSegmentedColormap.from_list("pixels", figures.PROBABILITY_RAMP)
    series = {"balanced, as trained": (figures.INK_SECONDARY, "as_trained", "balanced"),
              "balanced, corrected": (figures.TRAINING, "corrected", "balanced"),
              "unbalanced, as trained": (figures.VALIDATION, "corrected", "unbalanced")}
    for row, (model, result) in zip(np.atleast_2d(axes), results.items()):
        labels = result["balanced"]["label"].to_numpy()
        burned_share = labels.mean()

        # 1. How the pixels' probabilities are spread over the domain
        bins = np.linspace(0, 1, 101)
        for label, (colour, column, recipe) in series.items():
            row[0].hist(result[recipe][column], bins=bins, density=True, histtype="step", color=colour,
                        linewidth=1.5, label=f"{label} (mean {result[recipe][column].mean():.2f})")
        row[0].axvline(burned_share, color=figures.INK, linestyle=":", linewidth=1)
        row[0].text(burned_share + 0.01, 0.97, f"{burned_share:.1%} burned", transform=row[0].get_xaxis_transform(),
                    fontsize=7, va="top")
        row[0].set(xlim=(0, 1), xlabel="probability of burning", ylabel="density of pixels")
        row[0].set_title(f"{model}: probabilities over the pool", loc="left", fontsize=9)
        row[0].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.88))

        # 2. Pixel against pixel
        balanced, unbalanced = result["balanced"]["corrected"], result["unbalanced"]["corrected"]
        cells = row[1].hexbin(balanced, unbalanced, gridsize=70, extent=(0, 1, 0, 1), bins="log", mincnt=1,
                              cmap=ramp, linewidths=0)
        row[1].plot([0, 1], [0, 1], color=figures.INK_SECONDARY, linewidth=1, linestyle="--")
        full = result["agreement"]["balanced vs unbalanced, 15 models each"]
        row[1].text(0.03, 0.97, f"correlation {full['correlation']:.3f}\nrank correlation "
                    f"{full['rank_correlation']:.3f}\nmedian difference {full['median_abs_difference']:.3f}",
                    transform=row[1].transAxes, fontsize=7, va="top")
        row[1].set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="balanced, corrected",
                   ylabel="unbalanced, as trained")
        row[1].set_title("the same pixel, two recipes", loc="left", fontsize=9)
        bar = figure.colorbar(cells, ax=row[1], shrink=0.8)
        bar.set_label("pixels (log scale)", fontsize=7)
        bar.ax.tick_params(labelsize=7)

        # 3. Reliability: predicted against observed burned share
        for label, (colour, column, recipe) in series.items():
            table = calibration_table(labels, result[recipe][column].to_numpy(), n_bins=10)
            row[2].plot(table["predicted"], table["observed"], color=colour, linewidth=1.5, marker="o",
                        markersize=4, label=label)
        row[2].plot([0, 1], [0, 1], color=figures.INK_SECONDARY, linewidth=1, linestyle="--")
        row[2].set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="predicted probability (bins of 0.1)",
                   ylabel="share that burned")
        row[2].set_title("do the probabilities mean what they say?", loc="left", fontsize=9)
        row[2].legend(fontsize=7, loc="upper left")
    return figure


def caught_share(labels, probabilities, flag_share):
    """The share of the burned pixels among the flagged ones: recall when flagging the top flag_share of pixels.

    flag_share "burned" flags as many pixels as burned (the report's rule).
    Flagging by count needs no correction: within a round it keeps the order.
    """
    n_flagged = int(round((labels.mean() if flag_share == "burned" else flag_share) * len(labels)))
    top = np.argpartition(-probabilities, n_flagged)[:n_flagged]
    return labels[top].sum() / labels.sum()


def caught_by_round(rounds):
    """Per round and flag share, the burned share caught by each set of round ensembles (rounds: {key: frame})."""
    rows = []
    for flag_share in FLAG_SHARES:
        for (repeat, fold), _ in rounds["balanced"].groupby(["repeat", "fold"]):
            row = {"flagged": flag_share, "repeat": repeat, "fold": fold}
            for key, frame in rounds.items():
                in_round = frame[(frame["repeat"] == repeat) & (frame["fold"] == fold)]
                row[key] = caught_share(in_round["label"].to_numpy(), in_round["as_trained"].to_numpy(), flag_share)
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_caught(table):
    """Does either recipe catch more burned pixels? The 5-start ensembles' means, their paired difference over the
    12 rounds, and the same gap for 2-start ensembles: between the recipes, and between two sets of starts (luck)."""
    table = table.assign(
        difference=table["unbalanced"] - table["balanced"],
        recipe_gap_2_starts=(table["unbalanced B"] - table["balanced A"]).abs(),
        luck_gap_2_starts=((table["balanced B"] - table["balanced A"]).abs()
                           + (table["unbalanced B"] - table["unbalanced A"]).abs()) / 2)
    return table.groupby(["model", "flagged"], sort=False).agg(
        balanced=("balanced", "mean"), unbalanced=("unbalanced", "mean"),
        difference=("difference", "mean"), difference_min=("difference", "min"),
        difference_max=("difference", "max"),
        rounds_unbalanced_ahead=("difference", lambda differences: int((differences > 0).sum())),
        recipe_gap_2_starts=("recipe_gap_2_starts", "mean"), luck_gap_2_starts=("luck_gap_2_starts", "mean"))


def draw_difference_histograms(differences):
    """Per model: how far the pixels move when the recipe changes, beside how far they move by luck alone.

    differences: {model: {label: per-pixel differences}}, all 6 models against
    6. If balancing changed nothing, its curve would sit on the luck curves;
    a wider curve means it moves pixels more than a reseed does.
    """
    colours = {"unbalanced minus balanced": figures.VALIDATION,
               "balanced minus balanced (luck only)": figures.TRAINING,
               "unbalanced minus unbalanced (luck only)": figures.INK_SECONDARY}
    # Short legend names, so the legend fits beside the peak
    short = {"unbalanced minus balanced": "recipe: unbalanced - balanced",
             "balanced minus balanced (luck only)": "luck: balanced - balanced",
             "unbalanced minus unbalanced (luck only)": "luck: unbalanced - unbalanced"}
    figure, axes = plt.subplots(1, len(differences), figsize=(5.2 * len(differences), 3.4), layout="constrained")
    bins = np.linspace(-0.2, 0.2, 81)
    for axis, (model, model_differences) in zip(np.atleast_1d(axes), differences.items()):
        for label, values in model_differences.items():
            typical = np.sqrt(np.mean(values.to_numpy() ** 2))
            axis.hist(values.clip(-0.2, 0.2), bins=bins, density=True, histtype="step", linewidth=1.5,
                      color=colours[label], label=f"{short[label]}\ntypical {typical:.3f}")
        axis.set(xlim=(-0.2, 0.2), xlabel="change in a pixel's probability (6 models against 6)",
                 ylabel="density of pixels")
        axis.set_title(f"{model}: recipe against luck", loc="left", fontsize=9)
        axis.legend(fontsize=7, loc="upper left")
    figure.text(0.5, -0.04, "typical = root mean square of the pixels' changes; changes beyond +/-0.2 are counted "
                "in the end bins", ha="center", fontsize=7, color=figures.INK_SECONDARY)
    return figure


def main():
    figures.use_report_style()
    OUTPUT.mkdir(exist_ok=True)
    level_rows, agreement_rows, part_rows, band_tables, caught_tables, results, differences = [], [], [], [], [], {}, {}
    grid = None
    for model, (balanced_name, unbalanced_name) in PAIRS.items():
        print(f"== {model}: {balanced_name} against {unbalanced_name}")
        pixels, rounds = {}, {}
        for recipe, name in (("balanced", balanced_name), ("unbalanced", unbalanced_name)):
            predictions, shares, downsampled = read_run(name)
            expected = recipe == "balanced"
            if downsampled != expected:
                raise ValueError(f"{name}: saved config says downsampled = {downsampled}, expected {expected}")
            for starts, key in ((ALL_STARTS, recipe), (HALF_A, f"{recipe} A"), (HALF_B, f"{recipe} B")):
                rounds[key] = round_ensembles(predictions, starts)
                pixels[key] = out_of_fold(rounds[key], shares, downsampled)
            grid = saved_config(name)["data"]["grid"]
            del predictions
        # Same pixels in the same order, with the same labels, in every set
        reference = pixels["balanced"]
        for key, frame in pixels.items():
            if not (frame.index.equals(reference.index) and frame["label"].equals(reference["label"])):
                raise ValueError(f"{model} {key}: pixels or labels differ from the balanced run's")
        labels = reference["label"].to_numpy()

        level_rows += [levels(pixels[recipe], model, recipe) for recipe in ("balanced", "unbalanced")]
        comparisons = {
            "balanced vs unbalanced, 15 models each": ("balanced", "unbalanced"),
            "balanced vs balanced (starts 1-2 vs 3-4), 6 each": ("balanced A", "balanced B"),
            "unbalanced vs unbalanced (starts 1-2 vs 3-4), 6 each": ("unbalanced A", "unbalanced B"),
            "balanced 1-2 vs unbalanced 3-4, 6 each": ("balanced A", "unbalanced B"),
            "unbalanced 1-2 vs balanced 3-4, 6 each": ("unbalanced A", "balanced B"),
        }
        result = {"balanced": pixels["balanced"], "unbalanced": pixels["unbalanced"], "agreement": {}}
        for comparison, (first, second) in comparisons.items():
            scores = agreement(pixels[first]["corrected"].to_numpy(), pixels[second]["corrected"].to_numpy(), labels)
            result["agreement"][comparison] = scores
            agreement_rows.append({"model": model, "comparison": comparison, **scores})
        results[model] = result
        part_rows.append({"model": model, **balancing_part(result["agreement"])})
        band_tables.append(difference_by_band(pixels["balanced"]["corrected"], pixels["unbalanced"]["corrected"])
                           .assign(model=model))
        caught_tables.append(caught_by_round(rounds).assign(model=model))

        # Maps of the whole pool; the test blocks are blank
        probability_panels = {"burned 2010-2024": reference["label"],
                              "balanced, corrected (15 models)": pixels["balanced"]["corrected"],
                              "unbalanced (15 models)": pixels["unbalanced"]["corrected"]}
        figure = figures.probability_map(probability_panels, grid)
        figure.suptitle(f"{model}: out-of-fold burn probability, balanced against unbalanced", fontsize=10)
        figure.savefig(OUTPUT / f"maps_probability_{model}.png")
        plt.close(figure)
        # Three differences of the same size (6 models against 6, different starts): the first changes the
        # recipe, the other two only the starts, so they show what luck alone looks like
        differences[model] = {
            "unbalanced minus balanced": pixels["unbalanced B"]["corrected"] - pixels["balanced A"]["corrected"],
            "balanced minus balanced (luck only)": pixels["balanced B"]["corrected"] - pixels["balanced A"]["corrected"],
            "unbalanced minus unbalanced (luck only)": pixels["unbalanced B"]["corrected"]
                                                       - pixels["unbalanced A"]["corrected"],
        }
        figure = figures.change_map({f"{title}\nstarts 3-4 minus starts 1-2, 6 models each": values
                                     for title, values in differences[model].items()}, grid, limit=0.1)
        figure.suptitle(f"{model}: how much each pixel moves, recipe against luck", fontsize=10)
        figure.savefig(OUTPUT / f"maps_difference_{model}.png")
        plt.close(figure)

    level_table, agreement_table = pd.DataFrame(level_rows), pd.DataFrame(agreement_rows)
    part_table, band_table = pd.DataFrame(part_rows), pd.concat(band_tables)
    level_table.to_csv(OUTPUT / "levels.csv", index=False)
    agreement_table.to_csv(OUTPUT / "agreement.csv", index=False)
    part_table.to_csv(OUTPUT / "balancing_part.csv", index=False)
    band_table.to_csv(OUTPUT / "difference_by_band.csv", index=False)
    caught_table = pd.concat(caught_tables)
    caught_table.to_csv(OUTPUT / "caught_by_round.csv", index=False)
    figure = draw_distributions(results)
    figure.savefig(OUTPUT / "distributions.png")
    plt.close(figure)
    figure = draw_difference_histograms(differences)
    figure.savefig(OUTPUT / "difference_histograms.png", bbox_inches="tight")   # keeps the footnote
    plt.close(figure)

    pd.set_option("display.width", 220)
    print("\nProbability level over the pool:")
    print(level_table[["model", "recipe", "burned_share", "mean_as_trained", "mean_corrected", "corrected_q10",
                       "corrected_q50", "corrected_q90", "corrected_q99"]].round(3).to_string(index=False))
    print("\nPixel by pixel:")
    print(agreement_table.round(3).to_string(index=False))
    print("\nThe 15-model difference split into the starts' luck and balancing's own part (root mean square):")
    print(part_table.round(4).to_string(index=False))
    print("\nUnbalanced minus balanced, by tenths of the balanced probability:")
    print(band_table.round(3).to_string(index=False))
    print("\nShare of the burned pixels caught, flagging the top 5%, as many as burned, or the top 30% "
          "(mean over the 12 rounds; 5 starts each):")
    print(summarise_caught(caught_table).round(3).to_string())
    print(f"\nWritten to {OUTPUT}")


if __name__ == "__main__":
    main()
