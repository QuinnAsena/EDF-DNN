# Plan for the training results report

> Written 2026-12-29, to park the report while the results settle.
> The report is `reports/training_results.qmd`: for colleagues, talking points
> only, every number read from `runs/` through `src/edf_dnn/report/`.
> Tick items here as they are done; decisions that change go in NOTES.

## Waiting on

- [x] **Balancing decision** (2026-12-30): no balancing for any model. The
      unbalanced MLP and CNN both tied their balanced runs. The MLP grids
      rerun unbalanced (same run names); calibration leaves the main tables.
      The balanced runs stay live as `<name>_balanced` (runs and configs).
- [ ] **The MLP reruns** (`mlp_single`, `mlp_two_layer`, `mlp_tapered`,
      unbalanced), after the CNN and U-Net tuning. Until they finish, the
      report's MLP sections are empty, or point them at the `_balanced` runs.
- [ ] **Which CNN run** the report shows: `cnn_patch_low_rate`'s ensemble came
      out below `cnn_patch_unbalanced`'s (NOTES 2026-12-30), so not settled.
- [ ] **`unet_wide`** (stopped by the crash at 655 of 1,152 trainings;
      resumable). Decides which U-Net run the report shows.
- [ ] **Second round** (5 starts for the top settings), if we run it.

## Decided (2026-12-29)

- **Headline numbers are the ensemble's** (60 models): test set and
  cross-validation (half 2, mean ± SD over 12 folds) side by side.
- **Single final models leave the report.** Remove the `print_final_model`
  calls in the model sections and the "Single models" callout.
- **Ranking table:** done. Columns are the searched hyperparameters, best epoch
  (median), half-2 ROC AUC (mean ± SD) and half-2 average precision. Settings
  held at one value are named above the table, read from the config. "Folds
  done" shows only while a run is going.
- **No comparison with the colleague's XGBoost document.** Our results only.
- **The unbalanced CNN side check stays out** for now.

## Each model's section (MLP, CNN, U-Net)

1. Ranking table (selection). Exists.
2. Learning curves of the chosen setting. Exists.
3. **Best-result table, new:** metric | test set | cross-validation (half 2,
   mean ± SD), for the ensemble. All metrics: ROC AUC, average precision,
   Brier skill, log loss, mean probability beside the burned share, the
   threshold, and recall, specificity, precision and TSS at it.
   New piece `print_best_result(name)`.
4. **Within-family comparison table:** the three MLP structures; the U-Net if
   more than one U-Net run or depth is shown. Not for the CNN (one structure).

## Calibration

- **Decided 2026-12-30: everything runs unbalanced.** The section shrinks to
  one or two talking points: why there's no balancing (van den Goorbergh et
  al. 2022), and the two checks that showed it ranks as well (MLP and CNN,
  NOTES 2026-12-30). The correction code stays, for a balanced run.

## Thresholds and maps

- **Show 4–6 threshold rules** as a grid of maps or one tab per rule, with a
  table of each rule's threshold and what it catches.
- Candidates:
  - 0.5, as a reference only;
  - as many as burned (flags as many cells as burned);
  - maximum TSS (true skill statistic);
  - sensitivity = specificity;
  - maximum F1 (balances precision and recall);
  - a cost ratio (a missed burn costs k false alarms).

  `train/thresholds.py` has 0.5, as many as burned, maximum TSS and the cost
  ratio. Sensitivity = specificity and maximum F1 would be new (with tests).
- Thresholds are chosen on half 1 of the out-of-fold predictions, never on
  half 2 or the test set.
- **Maps:**
  - probability (classes);
  - an outcome map per rule (caught, missed, false alarm, correct "no");
  - zoom windows.

  The code exists (`print_probability_maps`, `print_outcome_maps`) but isn't
  placed in the report yet.

## Metric tabs ("Metrics on the test set")

- Keep one tab per metric.
- Switch them from the single final model to the ensembles (corrected, if
  balanced). The threshold metrics then use the chosen rule, not 0.5.
- **Deferred:** which model the figures show (the best ensemble in
  cross-validation, or one named model).
- **To review:** the two figures in "Which model does best?" (each fold as a
  line across the models; differences against FeedforwardTwo on the same
  folds). Keep, change or drop.

## The standard figures, and where they are

| Figure | What it shows | In the report? |
|---|---|---|
| Confusion matrix | 2 × 2 counts at a threshold: caught, missed, false alarms, correct "no"s | Yes: first metric tab |
| ROC curve | true against false positive rate over all thresholds | Yes: ROC AUC tab |
| Precision–recall curve | precision against recall over all thresholds | Yes: average precision tab |
| Metrics against threshold | recall, specificity, precision, TSS as the threshold moves | Yes: their tabs |
| Reliability (calibration) diagram | predicted probability against the share that burned | Yes: calibration tab |
| Learning curves | loss and half-1 ROC AUC by epoch | Yes: model sections |
| Predicted probabilities by class | histograms for burned and unburned cells | No; optional |
| Maps | probability, outcomes per rule | Code exists, not placed |
| Score by distance from training | does skill hold away from training blocks? | Scratch only (`distance_curves_ensembles.py`) |

## Summary section (once results are final)

- The best model of each family, and one comparison table of the ensembles:
  - cross-validation ROC AUC (mean ± SD);
  - test ROC AUC and average precision;
  - Brier skill;
  - recall and precision at the chosen rule.
- Key maps.
- **Place matters more than model:** folds range 0.73–0.84, models about 0.01.
- Possibly: one network is a lottery and averaging fixes it (less so for the
  CNN at lower learning rates).

## Numbers to update when the results are final

- `training_results.qmd`:
  - FeedforwardTwo's take-home list (now single-model numbers);
  - the metric-tab talking points;
  - the CNN notes (epoch 1, learning rate);
  - the U-Net section.
- `modelling_process.qmd`: quoted values (TODO has the list).

## Order of work

1. Results settle (the waiting list above).
2. Code: `print_best_result`, ensembles in the metric tabs, the comparison
   table, extra threshold rules if wanted; tests.
3. Report: swap the calls, remove the single models, place the maps, update
   the numbers, write the summary.
