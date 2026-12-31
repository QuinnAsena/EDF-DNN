# NOTES.md

Narrative log of decisions and findings. Stable reference is in
[CLAUDE.md](../CLAUDE.md); open items are in [TODO.md](TODO.md).

**Which data an entry used.** Entries before 2026-12-08 used the
development data (geocomp-2025 rasters, 25 variables), retired 2026-12-11:
their numbers describe methods and decisions, not results for the real
data. From 2026-12-08 to 12-10, the first version of the real data
(1,713,120 pixels). From 2026-12-11, the colleague's update of 2026-12-10
(1,311,645 pixels: cells with forest >= 20% only).

## Why a new repo (2026-10-27)

geocomp-2025 started as a course project and is now an EDF project. Its
structure (one folder per model variant, settings as constants in code,
full-batch training, tabular-only data) would not scale to CNN and U-Net work
or to cluster runs. All its outputs were stale. A fresh repo was simpler than
restructuring in place.

## Findings carried over from the geocomp-2025 review (2026-10-26)

- **Historical CSV has no pixel key.** The raster has coordinates, but x/y and
  cell number were not exported to the CSV, so its rows can only be matched to
  pixels by row order, which is unsafe.
- **Cell numbers are grid-specific.** The future CSV's `ID` is the 1-based,
  row-major cell number of the future raster (verified for all 563,783 cells).
  The historical raster has a larger extent, so the same pixel has a different
  cell number there (future 436 = historical 500594).
- **Grids are aligned.** Both are 1 km, same Lambert Conformal Conic CRS. The
  future grid sits at a whole-cell offset inside the historical grid
  (547 columns, 259 rows), so cropping aligns them exactly.
- **Future raster is uint32.** All 179 bands are whole numbers: fractions are
  0 or 1 and FWI is rounded. Use the future CSV for values.
- **Variable overlap.** Historical CSV has 149 columns, future 89, 58 shared.
  FFMC, DMC, DC, ISI, BUI and DSR exist only in historical.
- **No target leakage from years-since-burn.** Burned pixels are not
  disproportionately "recently burned". ysb is capped at 100, probably
  meaning "no recorded fire"; to confirm with the data producers.
- Old MLP results (single split, not CV): two-layer downsampled best,
  validation AUC about 0.86; single-layer about 0.80 with either imbalance method.

## Known harmless messages (2026-10-27)

- **"Error in sys.excepthook: Original exception was:"** with nothing after it,
  printed when a script that used `rioxarray.open_rasterio` exits. It comes
  from rioxarray/xarray's file cache being cleaned up during Python shutdown,
  and appears with plain rioxarray too. Data are unaffected. Deleting the
  stack and running `gc.collect()` before the script ends avoids it.
- **PendingDeprecationWarning "Use `@` matmul instead of `*`"** from inside
  rioxarray, triggered by a newer `affine` package. Filtered in pytest via
  `pyproject.toml`. Upstream will fix it; if rioxarray ever breaks on affine,
  this is the first suspect.

## Audit after a three-week break (2026-11-17)

Findings, all checked on the development data:

- **Cropping to the future grid loses no data.** All 77,005 burned cells and
  563,732 of the 563,735 valid `burned01` cells lie inside the future grid.
  The rest of the historical extent is empty (NaN). Burned share: 13.7%.
- **The cropped stack fits in memory.** 26 bands (target + 25 predictors) of
  1081 x 1329 cells is about 150 MB as float32.
- **All 25 configured variables exist** in the historical raster, the future
  raster and the future CSV.
- **The historical CSV is short by 705 rows** (563,030 rows against 563,735
  valid cells), another reason to read the raster instead.
- **Selecting bands by position would have gone wrong.** geocomp-2025's
  `cnn_2d/spatial_prep.py` took the first 26 historical and first 25 future
  bands. That picks e.g. `fwi_spring_*` and `ffmc_*` instead of `tcc`, the
  `ysb_*` and terrain variables: wrong layers for 13 of 25 historical and 8 of
  25 future predictors, with no error raised.

Decisions:

- **Back to running MLPs first.** Rebuild the old pipeline in the new structure
  with random stratified folds, as in geocomp-2025, before adding spatial
  folds and future prediction. Same splitting logic on nearly the same pixels
  means the old AUCs are a fair check of the port. Spatial block CV will
  likely score lower afterwards; that is the honest number, not a regression.
- **Nothing else needed from geocomp-2025.** `spatial_test.R` is replaced by
  `grid.py`, `verify_cv.py` is not needed, and the old
  `drivers_historical_aligned_to_future.tif` is rebuilt in memory by the crop.
- **Docs moved to `docs/`** (with a repo description and an ML glossary), and
  `jobs/` renamed `cluster_jobs/`. `manual_zone/` now holds only `reference/`
  and `scratch/`.

## Crop and pixel table on the development data (2026-11-17)

- **The pixel table cross-references the future data exactly.** On the cropped
  grid, `cell_id` is the future CSV's `ID`. Joined on it, the static terrain
  layers agree to about 1e-11 (elevation) and 1e-13 (slope) for all 563,162
  shared pixels; the same join shifted by one cell gives 561,187 mismatches.
- **563,475 complete pixels** (no missing value in any of the 26 bands), of
  563,732 with a valid `burned01`. The 257 dropped pixels (14 burned) each
  miss at least one predictor, mostly terrain or vegetation. 76,991 burned.
- **313 complete historical pixels have no row in the future CSV** (the two
  products have slightly different missing-value masks). No effect on
  training; matters only for which cells a future map can cover.
- **Why `crop_to_grid` checks alignment itself.** rioxarray's
  `rio.clip_box()` is a one-line `terra::crop()` look-alike and gives the same
  result on these aligned grids, but with a template shifted half a cell it
  silently returns 1,330 columns instead of 1,329, with no error.

## Metrics (2026-11-18)

- **One function, `compute_metrics`,** replaces the three copies in the old
  `train.py`. The old five numbers (ROC AUC, PR summary, Brier, recall and
  precision at 0.5) plus burned share, Brier skill score, log loss,
  specificity and TSS. Accuracy, kappa, F1 and MCC left out: accuracy and
  kappa depend on the burned share (always predicting "unburned" is 86%
  accurate), and F1/MCC repeat what recall, precision and TSS already show.
- **It refuses one-class labels and out-of-range probabilities.** sklearn 1.9
  returns NaN ROC AUC with only a warning when a set has no burned pixels
  (possible with spatial folds); logits passed without the sigmoid would
  leave ROC AUC unchanged but make Brier and recall meaningless.
- **Any other metric can be added later without retraining**, as long as the
  runs save per-pixel predictions (`cell_id`, label, probability). Only the
  metrics used during training (early stopping, picking the best
  hyperparameters) must be fixed before the runs.
- **Average precision replaces the trapezoid PR-AUC.** The PR curve is a
  staircase; straight lines between its corners misstate the area. On the
  four-pixel test example the two give 0.833 and 0.792. Old PR-AUC values are
  therefore not exactly comparable; ROC AUC is unchanged and is the number to
  compare with geocomp-2025.
- **Brier and recall/precision depend on how imbalance was handled.** A model
  trained on downsampled (50/50) data, or with `pos_weight`, predicts higher
  probabilities than the true 13.7% burn rate, which raises its Brier score
  and shifts recall/precision at 0.5. ROC AUC and average precision use only
  the ranking, so they compare fairly across imbalance methods. Brier
  baseline (always predicting the burned share): about 0.118.

## Scaling (2026-11-18)

- **sklearn's `MinMaxScaler`, saved as a pickle, as in geocomp-2025.**
  `normalise.py` only holds `save_scaler`/`load_scaler`, so the file name
  (`scaler.pkl` in the run folder) is defined once. A home-made version
  (statistics as CSV, plus a "standard" option) was drafted and dropped as
  overkill: fitted on a DataFrame, `MinMaxScaler` already refuses a table
  whose columns differ or come in a different order; `pixi.lock` pins the
  sklearn version, so the pickle loads on laptop and cluster alike (another
  version gives an `InconsistentVersionWarning`, not silence); and
  `data_min_`/`data_range_` give the numbers for raster stacks later.
- **That name check only works with plain-text column names.** xarray hands
  band names over as numpy's `str_` type, and sklearn then records no names
  and checks nothing, without a warning: reordered columns went through.
  Found in the real-data walkthrough; `to_pixel_table` now converts the names
  with `str()`, and a test fits a scaler on its output.
- **`flowacc_1km` is useless as scaled.** It runs from about 1,000 to 357
  million; after min-max scaling half the pixels are below 0.00001, so the
  network sees almost a constant. Options: log-transform it first, or drop it
  (`twi_1km` is already built from the log of flow accumulation). Decide with
  the final variable set.
- **Order of scaling and downsampling, to settle in `run.py`.** The old code
  downsampled the training fold first and fitted the scaler on what was left.
  Fitting on the full training fold is steadier, and gives the same scaling
  whichever imbalance method is used.
- **pandas gotcha, for later code:** assigning several columns at once
  (`df[names] = other`) matches columns by position, not name.

## Datasets and mini-batches (2026-11-19)

- **No `PixelDataset` class.** PyTorch's built-in `TensorDataset` does the
  job: `pixel_dataset` scales the predictors and bundles features, labels and
  `cell_id` (so predictions are matched back by `cell_id`, not row order).
  The hand-written Dataset comes with the CNN's `PatchDataset`.
- **Fetch whole batches, not single pixels.** A plain `DataLoader` fetches
  pixel by pixel and regroups: 4.9 s per epoch just for fetching 450,000
  pixels, more than the training itself (7.2 s per epoch in total with a
  two-layer MLP on the laptop CPU). `batch_loader` hands the DataLoader whole
  batches of row numbers (`BatchSampler`, `batch_size=None`): 0.4 s. On the
  real training pixels: 111 batches of 4096 per epoch, fetched in 0.42 s.
- **Why shuffle.** The pixel table is in map order, so unshuffled batches
  would each come from one strip of the map. Shuffled batches are random
  mixes of regions and of burned/unburned pixels, redrawn every epoch.

## Imbalance as an ensemble of downsampled runs (recorded 2026-11-19, for after the MLPs run)

Advice from Saverio Mancino (geocomp-2025 course, 2025-11-29) on the old
set-up: random training/validation split, training pixels downsampled to
50/50, validation left at the real ratio.

- **The set-up is sound.** Downsample only the training pixels; keep
  validation (and test) at the real ratio, as the map will be.
- **Better: repeat it and average.** Train many times, each with a different
  random sample of unburned pixels, and average the models' predictions.
  Together the runs use all unburned pixels and capture their variability
  instead of discarding most of them; each run is balanced, so there is no
  built-in bias, which also helps when explaining the model.
- **How many runs: more than double the class ratio.** The old training set
  had 61,540 burned and 388,884 unburned pixels (about 6.3 to 1), so at
  least about 13 runs, each with all burned pixels plus as many random
  unburned ones.
- **Cheaper alternative:** many small balanced runs that subsample the burned
  pixels too (e.g. 100 runs of 1,000 + 1,000). Also captures the variability
  among burned pixels, at the cost of less data per run.
- `pos_weight` (weighting the loss instead) was tried in geocomp-2025 without
  a clear gain.

Notes for when we get there:

- This is "EasyEnsemble": Liu, Wu & Zhou (2009), IEEE Transactions on
  Systems, Man, and Cybernetics B 39: 539-550,
  https://doi.org/10.1109/TSMCB.2008.2007853
- Mini-batches make it affordable: one downsampled run takes minutes on the
  laptop CPU, so 13+ runs is a small job array on the cluster.
- A single-model variant worth comparing: draw a fresh random set of unburned
  pixels every epoch, so one model sees them all over its training.
- Models trained on 50/50 data predict probabilities above the true burn
  rate, and so does their average. Rankings (ROC AUC, average precision) are
  unaffected; maps of absolute probability (and the Brier score) need a
  correction for the sampling ratio.

## Training curve with mini-batches (2026-11-19)

One run on the development data: two-layer MLP (hidden 128, dropout 0.1,
Adam 1e-3), training pixels downsampled to 50/50, random 80/20 split,
batches of 4096, 600 epochs (about 10 minutes on the laptop CPU).

- **Mini-batches vs full-batch** (a separate run on all 450,756 training
  pixels, not downsampled). Same model, same number of weight updates (111),
  same validation AUC (0.72); 1 mini-batch epoch took 2.7 s against 447 s
  for 111 full-batch epochs.
- **No overfitting within 600 epochs on random folds.** Validation AUC rose
  steadily: 0.81 at epoch 50, 0.87 at 300, 0.89 at 600 (the old two-layer
  downsampled result was about 0.86). Random folds flatter this: validation
  pixels sit next to training pixels. Expect an earlier plateau with
  spatial folds.
- **Validation loss is a poor early-stopping signal with downsampling.** It
  rose from one epoch to the next in 50% of epochs. The model is trained on
  50/50 but validated at the real 13.7%, so the loss mostly tracks how
  inflated the probabilities are, which wobbles, while the ranking improves
  steadily. Replaying stopping rules on the logged curve:

  | Watching | Patience | Stops at | Keeps epoch | Val AUC kept |
  |---|---|---|---|---|
  | val loss | 10 | 45 | 35 | 0.793 |
  | val loss | 20 | 96 | 76 | 0.821 |
  | val loss | 50 | 374 | 324 | 0.871 |
  | val AUC | 10 | 408 | 398 | 0.880 |
  | val AUC | 20+ | did not stop | 599 | 0.892 |

  Validation AUC fell from one epoch to the next in 38% of epochs.
- **Decided: early stopping watches validation ROC AUC** (also the metric
  for picking hyperparameters), `patience: 30`, `max_epochs: 1000` as a
  time cap. Run time is not a constraint (overnight or weekend runs are
  fine). With all validation metrics logged every epoch, one epoch takes
  about 1.1 s on the laptop CPU, so about 19 minutes per fold at 1000.

## Threshold for recall, precision and TSS (2026-11-19)

- **Not a hyperparameter.** The threshold changes nothing in training, early
  stopping (ROC AUC), hyperparameter choice or the probability maps; only
  recall, precision, specificity and TSS. It can be chosen afterwards from
  the saved validation predictions, without retraining.
- **0.5 is the right default for a model trained on 50/50 data.** On a
  downsampled-trained two-layer MLP (100 epochs, validation ROC AUC 0.83),
  TSS peaked at exactly 0.50 (0.493; 0.492 at 0.55; 0.405 at 0.30, 0.415 at
  0.70). In theory, 0.5 on the balanced scale is the burned share (13.7%) on
  the real scale: p_real = b p / (b p - p + 1) with b = burned/unburned =
  0.158 gives 0.137 at p = 0.5. Liu et al. (2005), Ecography 28: 385-393,
  https://doi.org/10.1111/j.0906-7590.2005.03957.x, compare threshold rules
  for species distribution models.
- The same model's mean predicted probability was 0.40 against a burned share
  of 0.136: the inflation noted in the ensemble entry above.

## Review before run.py (2026-11-19)

Full read of docs, configs and memory, plus an independent code review. No
correctness bugs in the implemented code. Fixed: a duplicated glossary row;
two comments in `datasets.py` that misdescribed `batch_size=None` and the
future `PatchDataset`; `open_stack` now refuses a variable listed twice; a
test that would have missed scaler leakage in `pixel_dataset`; smaller
wording fixes. For the `run.py` design:

- **Seed per fold and per hyperparameter setting.** Model initialisation,
  dropout and shuffling all draw from torch's one global random-number
  stream, and even evaluation loaders consume from it, so otherwise a
  setting's result depends on what ran before it.
- **Final retrain has no validation set,** so `fit` (which needs one) does not
  fit; train a fixed number of epochs from the folds' best epochs instead.
- Models are looked up by class name from the config, but
  `edf_dnn.models` does not expose the classes yet.
- Only the final model's scaler needs saving (per-fold results are kept as
  per-pixel predictions); create the run folder before saving into it.
- Use positions (`.iloc`), not labels, with `StratifiedKFold` indices.
- Paths in `data.yaml` must resolve from the repo root, not the working
  directory (cluster jobs start elsewhere).
- A fold's best-epoch validation AUC is slightly optimistic (the best of many
  epochs on that fold); only the held-out test score is unbiased.

## Decisions after the review (2026-11-19)

- **`pos_weight` dropped.** In geocomp-2025 it gave the same validation AUC
  as downsampling (single-layer: 0.798 weighted, 0.796 downsampled), and
  downsampling trains about 3.7x faster per epoch and is the base of the
  planned ensemble. Every training fold is downsampled; the `imbalance:`
  config key is gone.
- **MLP variants:** single-layer and two-layer (to compare with the old AUCs)
  plus the tapered MLP, which existed in geocomp-2025 but was never trained.
  The MLPs are a stepping stone; the real gains are expected from the CNN
  and U-Net.
- **Renames:** `predict` -> `predict_probabilities` (it serves validation,
  test and future pixels alike, and `edf_dnn.predict` is the future-map
  module); MLP layers `fc1`/`fc2`/`fc3` -> `hidden_layer`,
  `first_hidden_layer`, `second_hidden_layer`, `output_layer`.
- **Threshold stays 0.5** (see "Threshold" above).

## run.py, step (a) (2026-11-19)

- **Decided:** the scaler is fitted on the full training fold, then the fold
  is downsampled (the old code downsampled first): min and max then come
  from about 405,000 pixels instead of 111,000. The final model trains for
  the median best epoch across folds (the old code used the mean stop epoch,
  which runs `patience` epochs past the best); `cv_results.csv` will log the
  mean too, to compare.
- **Splits are shared by all experiments** (`test_fraction`, `n_folds`,
  `random_seed` in `data.yaml`) and saved per run in `splits.csv`. On the
  development data: 56,348 test pixels, a pool of 507,127 in 5 folds of
  about 101,400; burned share 0.137 in every one.
- **`dev_quick.yaml` is for building code only:** the old best two-layer
  setting with 20 epochs, writing to its own `runs/dev_quick/`. The real
  configs hold the full geocomp-2025 grid, which contains the old best
  settings, so the full runs give the comparison with the old AUCs.
- `mlp_baseline.yaml` was renamed `mlp_two_layer.yaml`; a test checks that
  every config's `name` matches its file name, so two configs can never
  write to the same run folder.

## run.py, step (b) (2026-11-23)

- **What it does:** `grid_settings` expands the config lists with sklearn's
  `ParameterGrid` (12 settings for the MLP grids); `train_one_fold` is
  `walkthrough_mlp.py` sections 3-7 as a function; `cross_validate` runs
  every setting on every fold. The architecture is looked up by its config
  name in `edf_dnn.models` (`get_architecture`).
- **Seed reset before every model** (`torch.manual_seed` inside
  `train_one_fold`), so each setting and fold gives the same result whatever
  runs before it, and can be rerun alone (later: one cluster job each).
- **Files:** `cv_folds.csv` (one row per setting and fold, including
  `epochs_run`, to spot runs that hit `max_epochs`), `cv_results.csv` (one
  row per setting: mean and sd of every validation metric, median and mean
  best epoch, `folds_done`; best mean ROC AUC first), `cv_history.csv`
  (every epoch) and `cv_predictions.parquet` (every validation pixel, per
  setting: about 5 MB per setting).
- **Parquet, not CSV, for predictions** (507,127 rows per setting): smaller,
  faster, keeps types, and R reads it with `arrow::read_parquet()`.
  `pyarrow` added to `pixi.toml`.
- **Crash guard:** the cv_ files are rewritten after every fold, so a crash
  loses only the fold in progress. No resume yet (later, with job arrays).
- **Tests and mutants:** six realistic bugs (no reseed, folds swapped,
  scaler fitted on validation, scaler fitted after downsampling, saving
  only at the end, best setting sorted last) are each caught by a test.
- **dev_quick end to end on the real data:** 3.5 minutes; fold 1 ROC AUC
  0.781, identical to `walkthrough_mlp.py`, so run.py reproduces the hand
  version. About 1.8 s per epoch at hidden size 256 (each epoch also scores
  101,400 validation pixels). If early stopping never triggers, a fold takes
  up to ~30 min (hidden 256) or ~19 min (hidden 128), so the two-layer grid
  could take about a day; the three grids together may not fit one weekend.
- **Rename:** `data/datasets.py` -> `data/batching.py` (and its test file):
  "datasets" read like the input data, not PyTorch's Dataset objects.

## Training checks against known answers (2026-11-24)

`manual_zone/scratch/verify_training.py`, fold 1, two-layer MLP (hidden 256,
dropout 0.2, learning rate 1e-3), after Karpathy's "A Recipe for Training
Neural Networks" (2019, http://karpathy.github.io/2019/04/25/recipe/):

- **Loss before training:** 0.695 (expected -log(0.5) = 0.693); mean
  probability 0.48.
- **Memorising 64 pixels:** training loss 0.70 -> 0.02 (100 epochs) ->
  0.0001 (500); ROC AUC 1.0. Gradients and optimizer are connected.
- **Baseline:** logistic regression (unpenalised, like `glm`) on the same
  scaled, downsampled pixels: validation ROC AUC 0.712.
- **Early stopping (patience 2):** best epoch 84 = the history's highest
  AUC, stopped at 86 = best + patience, and the restored weights reproduce
  epoch 84's AUC exactly (0.8415; the last epoch had 0.8406).
- **Still improving at 200 epochs:** with patience 5 the same model never
  stopped; at epoch 200 its validation ROC AUC was 0.874, already above
  geocomp-2025's 0.861 (single split). So the real runs (patience 30) will
  probably run long, and some may reach the 1000-epoch cap: check
  `epochs_run` and `best_epoch` in `cv_folds.csv`. Worst case for the
  two-layer grid is about a day.
- **Run folder checks** (`manual_zone/scratch/verify_run.py`, on
  `runs/dev_quick/`): every prediction sits in its own fold, no test pixel
  was predicted, labels match `burned01` by `cell_id`, metrics recomputed
  from `cv_predictions.parquet` equal `cv_folds.csv`, `cv_results.csv`
  equals the fold means and sds, and `cv_history.csv` agrees on best
  epochs. On a corrupted copy (two labels swapped, one best epoch changed)
  the label, metric and history checks all fail, as they should. Rerun it on
  each real grid once it finishes.
- **Rename:** `pixel_dataset` -> `table_to_tensors` (in `data/batching.py`).
  The old name said what kind of object comes back (a PyTorch Dataset) but
  not what the function does: pixel table in, scaled tensors out. The earlier
  entries above keep the old name.

## Burned fraction and spatial autocorrelation (recorded 2026-11-24, for later)

Two points raised by the user while reviewing the training loop.

**Burned fraction instead of 0/1.** The new master-grid data will give the
burned proportion of each 1 km pixel. What counts as "burned" then becomes
a choice instead of something inherited.

- **Threshold to 0/1.** Is a pixel with 1% burned (1 ha) a burned pixel?
  The threshold defines what the map predicts: "the probability that at
  least x% of the pixel burns". A low threshold adds edge pixels and mapping
  noise; a high one leaves fewer burned pixels to learn from. Worth a
  sensitivity check over a few thresholds.
- **Where it would live.** A small function that turns the fraction column
  into `burned01`, with the threshold in `configs/data.yaml`, rather than a
  separate script: every run's saved `config.yaml` then records which
  threshold it used.
- **Or model the fraction directly.** `BCEWithLogitsLoss` accepts targets
  between 0 and 1 (checked: a target of 0.3 works). The loss is smallest
  when the prediction equals the fraction, so the network predicts the
  expected burned fraction. This is fractional logistic regression (Papke &
  Wooldridge 1996, https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1),
  in R `glm(family = quasibinomial)` on the fraction. Costs: ROC AUC and
  average precision need 0/1 labels (score against a thresholded label, or
  use log loss and Brier score, which work with fractions); stratified folds
  and downsampling need classes (e.g. fraction > 0); most pixels are 0.
- **Ask the colleagues** how the current `burned01` was made (which
  threshold). New labels made the same way keep the new AUCs comparable with
  these.

**Spatial autocorrelation.** Two separate problems; the CNN solves only
the first.

- **In the model: the CNN helps.** A pixel's burn chance depends on its
  surroundings (fuel continuity, terrain, neighbouring land cover). The MLP
  sees only its own pixel. A CNN sees a patch around it, like adding
  `terra::focal()` summaries of every predictor, except that the CNN learns
  the weights. It uses spatial context in the predictors, but not the
  neighbours' labels, so some residual autocorrelation can remain.
- **In the evaluation: the CNN does not help.** With random folds, a
  validation pixel's neighbours are near-identical training pixels, so
  validation and test scores are optimistic (Roberts et al. 2017,
  https://doi.org/10.1111/ecog.02881; Ploton et al. 2020,
  https://doi.org/10.1038/s41467-020-18321-y, where a large mapping model
  that scored well under random cross-validation did much worse under
  spatial cross-validation). This affects training too, not only the
  reported numbers: early stopping and the grid search pick whatever scores
  best on those optimistic folds, which favours models that memorise local
  detail. A patch CNN makes it worse: neighbouring patches overlap, so a
  validation patch shares most of its input pixels with training patches.
- **Fix:** spatial block folds (`data/blocks.py` in TODO; plan.md, "Spatial
  blocks defined once"), with blocks larger than the CNN patch, or a buffer
  of at least the patch radius, so no patch straddles training and
  validation. Probably the test set too: hold out whole blocks rather than
  random pixels. (Revised 2026-12-02, see "Spatial folds: design": the
  buffer is set by how far labels are correlated, not by the patch radius.)

## run.py, step (c), and the first real grid (2026-11-25)

- **What it does:** `train_final_model(run_dir, device)` takes the best
  setting (first row of `cv_results.csv`), retrains it on the whole pool
  for the median of its folds' best epochs, and scores the test set once.
  It writes `model.pt` (the weights), `scaler.pkl` (fitted on every pool
  pixel, before downsampling), `final_history.csv` (training loss per
  epoch), `test_predictions.parquet` and `test_results.csv` (the setting,
  its epochs, the mean best epoch to compare, minutes, test metrics).
- **No early stopping in the final model.** No pixels are left to stop on:
  the test set must not steer training, or its score would flatter the
  model. The median best epoch comes from cross-validation instead.
- **Same recipe as a fold, by construction.** Two helpers, `prepare_loaders`
  (scale on all training pixels, downsample, batch) and `new_model` (reseed,
  build, optimizer, loss), are shared by `train_one_fold` and
  `train_final_model`. Moving them out of `train_one_fold` changed no
  number: history and predictions identical before and after.
- **Reads everything from the run folder** (`config.yaml`, `splits.csv`,
  the cv_ files), so it gives the same result straight after
  cross-validation or later with `--final-only`. It refuses to run if
  cross-validation is unfinished (fewer fold rows than settings x folds) or
  if the pixel table no longer matches `splits.csv` (the data changed).
- **Tests:** 5 new (63 in total). Five deliberate breaks were all caught:
  training on test pixels too, worst setting instead of best, saving an
  untrained model, scaler on downsampled pixels, scoring pool pixels as test.
- **On `dev_quick`** (`--final-only`, 20 epochs, 0.9 min): test ROC AUC
  0.794 against a cross-validation mean of 0.780. Higher, as expected for
  an undertrained model: the pool is 5/4 of a training fold, so each epoch
  has 34 batches instead of 28, about 20% more weight updates for the same
  number of epochs. For fully trained models the gap should shrink; if test
  is far below the cross-validation mean, the setting choice overfitted the
  folds.
- **Grid made smaller while on development data:** learning rate 1e-4
  dropped from all three MLP configs (slowest to learn, the most likely to
  hit the 1000-epoch cap). 8 settings x 5 folds = 40 models per grid, at
  most about 16 h for the two-layer grid.
- **`mlp_two_layer` started 2026-11-25** in the background (see the runbook,
  "Running an experiment"), before step (c) was written; run
  `--final-only` on it once cross-validation has finished. Its
  `git_commit.txt` says "uncommitted changes: yes": only the learning-rate
  edit, which the run folder's `config.yaml` records.

## Spatial folds: design (2026-12-02)

From the user's write-up (with another Claude) and two rounds of questions.
Nothing coded yet; the steps are in TODO.md.

**What spatial folds are for here.** The task is "same pixels, new
climate": the projection is made on the pixels we train on, and the
historical map is already known, so its accuracy is not the goal. (NNDM,
which matches the cross-validation distances to the prediction distances,
would even endorse random folds: every prediction pixel is a training
pixel.) The blocks serve model selection. Static predictors (six terrain
variables, and even smooth climate summaries) can combine into a pixel's
address. Random folds reward a model that memorises "this address burned",
because the address's neighbours are in training; that memory can't respond
to a new climate. Held-out blocks reward only general driver-fire rules,
which carry into the future. Early stopping, the grid search, scaling and
downsampling already run on the folds, so they become spatial with them.

**Not assumed:**

- Temporal blocks (train on early years, validate on later ones): the data
  cube is too sparse. Work with what we have.
- Area of applicability (Meyer & Pebesma 2021,
  https://doi.org/10.1111/2041-210X.13650): parked, to avoid mission creep.
  If ever, at the `predict.py` stage, as the multivariate version of future
  values outside the scaler's 0-1 range.

**The label overlays ~40 years of fire perimeters** (the user; years to
confirm with the colleagues). Almost all of interior Alaska burned at some
point, so almost every pixel there is near a burned pixel, even when the
fires were decades apart.

- A variogram of `burned01` would measure the fire regime (regional, and
  largely explained by climate and vegetation), not the leak. A buffer sized
  from it would be far too large: over-compensation, which makes spatial
  cross-validation pessimistic (Wadoux et al. 2021,
  https://doi.org/10.1016/j.ecolmodel.2021.109692). Dropped from the plan.
- The leak to guard against is narrower: labels shared by neighbours beyond
  what the predictors explain (where one fire happened to spread). Without
  fire years or IDs it can't be told apart from the regime on the map, but
  it can be measured: does being close to training pixels raise the
  validation score?

**Buffer on the validation side, sized by measurement.** A classic buffer
(blockCV's `cv_buffer`; Ploton et al. 2020) drops training pixels within d
of validation pixels. For 50 km blocks with 1 fold in 5 held out, geometry
alone loses about 9% of training pixels at d = 5 km, 19% at 10 km and ~40% at
20 km, burned ones included, and burned pixels are the scarce class.
Instead, keep every training pixel and score only validation (and test)
pixels at least d from the nearest training pixel. Same guarantee (no scored
pixel has a training pixel within d), but over-compensating costs evaluation
pixels (~100,000 per fold, plenty), not training data. And d can be chosen
after the fact from the saved predictions, without retraining.

1. Square blocks from x // B and y // B (B = 50 km to start; the demo
   compares 25, 50 and 100 km). Whole blocks to the test set (10%) and to 5
   folds with `sklearn.model_selection.StratifiedGroupKFold` (groups =
   blocks, so no block is split; it spreads the burned and the unburned
   pixels each evenly over the folds, so burned share and fold size both
   balance). One fold map in `splits.csv`, shared by every model.
2. For each validation and test pixel, the distance to the nearest training
   pixel (`scipy.spatial.KDTree` on x/y; in R `FNN::get.knnx()`), saved with
   its prediction.
3. One blocked grid with d = 0. From the saved predictions: validation ROC
   AUC by distance bin, and the settings' ranking and best epochs at a few
   values of d. A flat curve and unchanged decisions mean d = 0: blocks
   alone are enough. If the score is inflated near training, d is where the
   curve flattens; early stopping, the grid search and the test score then
   use only pixels >= d (one rerun).
4. CNN phase: the same map and d, checked with the CNN's own curve.

Block size can over-compensate too: very large blocks turn validation into
regional extrapolation (a whole fire regime held out), which is pessimistic
for a same-pixels task. The distance curve also shows blocks that are too
small: AUC still falling at the largest distances inside a block.

**Correction to 2026-11-24 (CNN buffer).** "A buffer of at least the patch
radius" overstates it for the patch CNN. A training patch whose window
reaches into a validation block borrows only predictors, which are known
everywhere in the future too. What leaks is a label: a nearby training pixel
with a near-identical window and, by autocorrelation, probably the same
label. Beyond the distance where labels stop being correlated, a matching
window just copies an unrelated label. So d is set by label correlation for
both models; the CNN's near-identical windows may exploit it more, hence its
own curve in step 4. The patch rule does hold for the U-Net: its tiles carry
a label for every pixel, so tiles stay inside blocks and other folds' labels
are left out of the loss.

**One language.** Nothing here needs R: block ids are integer division, the
fold assignment and the distances are verified scikit-learn and SciPy
functions. blockCV's remaining extra, `cv_spatial_autocor()` (a variogram),
is the step dropped above.

**Random-fold baseline to compare against:** `mlp_two_layer`, best setting
hidden 256, dropout 0.1, learning rate 1e-3: cross-validation ROC AUC 0.918,
test 0.928, average precision 0.689. Expect lower scores on blocks; the size
of the drop is itself informative.

**`verify_blocks.py` on the development data (2026-12-02),** 30 seconds:

- 50 km blocks: 293 blocks hold data; half are full (2,500 pixels), the
  rest are cut by the coast and the study-area edge (smallest: 3 pixels).
- `StratifiedGroupKFold`: folds of 100,789 to 101,839 pixels, burned share
  0.131 to 0.140; test set 9.9% of pixels, burned share 0.129 (overall
  0.137). No block in two folds or in both pool and test.
- Distance from a validation pixel to the nearest training pixel: with
  random folds, 99.3% have a training pixel right next to them (1 km). With
  50 km blocks: median 11 km over all five folds (10 km in fold 1), about a
  fifth within 5 km, up to 50 km (blocks next to same-fold or test blocks).
- Validation pixels kept at d = 2, 5 and 10 km: 94%, 78% and 55% (test:
  93%, 73%, 45%). Better than the geometry estimate above, because some
  neighbouring blocks share a fold and the study-area edge has no training
  pixels behind it.
- Every planned distance bin holds at least 3,500 burned pixels, so an AUC
  per bin is stable. The burned share falls slightly from block edges
  (0.146) to block centres (0.130).
- Block sizes compared (median distance; validation kept at d = 5 km):
  25 km: 6 km, 59%; 50 km: 11 km, 78%; 100 km: 20 km, 89%, but only 87
  blocks, a test set of about 8 blocks and fold burned shares from 0.127 to
  0.151. 50 km is the middle ground to start with.

**Repeated spatial cross-validation (the user's question, 2026-12-02).**
Training already uses every pool pixel: each trains in 4 of the 5 rounds,
the final model trains on all of them, and the validation-side buffer drops
none. What a buffer d > 0 leaves out is scoring: each pixel validates once,
and edge pixels then go unscored. Repeating the whole cross-validation with
the block grid shifted (e.g. by half a block) and new fold draws turns edge
pixels into scored pixels, and shows how much the setting ranking depends
on one arbitrary block placement (repeated spatial cross-validation;
Schratz et al. 2019, https://doi.org/10.1016/j.ecolmodel.2019.06.002, used
100 repetitions). Cost: a full grid per repetition, so decide after the
distance curve: with d = 0 every pixel is scored anyway. Not a bootstrap
(that samples with replacement); a bootstrap fits elsewhere, cheaply: a
confidence interval on the test AUC by resampling test blocks from the
saved predictions, no retraining. The other "unused pixels" are the
unburned ones dropped by downsampling: that is the EasyEnsemble item.

**`data/blocks.py` (2026-12-02).** Four functions, mirroring `splits.py`:
`assign_blocks` (block id from x/y; `offset_km` shifts the block grid, for
repeated spatial cross-validation later), `hold_out_test_blocks` and
`assign_block_folds` (whole blocks, `StratifiedGroupKFold`; both read a
`block_id` column, so block ids travel with their pixels and can't be
matched by row order), and `distance_to_training_km` (`KDTree`).

- 8 tests on a made-up 100 x 100 km grid whose burn chance varies by 10 km
  square (0 to 41% burned per block), so stratification has work to do.
  The distance is checked by hand (including a diagonal: straight-line,
  not grid steps) and against brute force over every pair.
- Eight deliberate breaks, all caught: offset ignored, rows ignored (strips
  instead of squares), folds that split blocks, folds not stratified
  (`GroupKFold`), seed ignored, pool and test swapped, metres instead of
  km, grid-step instead of straight-line distance.
- On the real data the functions reproduce `verify_blocks.py` exactly
  (blocks, test set, fold sizes and burned shares, distances), in 4 seconds.
- Not yet used by `run.py`: that is the next step.

**Parked until the master-grid data arrive (2026-12-02).** The design is
settled and `blocks.py` is built and tested. What is left needs the real
data: the block size (rerun `verify_blocks.py`), the buffer d (from a
blocked grid's distance curve) and repeated spatial cross-validation (the
user wants it; overnight runs are fine). Tuning these on the development
data would tune them to the wrong data. The `run.py` wiring is plumbing that
fits in naturally when `run.py` is generalised for the CNN. Meanwhile: the
patch CNN. Its scores on random folds are for "does it learn" checks only,
never for comparison with the MLP: overlapping windows make random folds
leakier for a CNN than for the MLP.

## Patch CNN: plan (2026-12-02)

The user's CNN background is the geocomp course (Class 5, 2025 and 2026):
image classification of ready-cut chips (SAT-6 28 x 28, LeNet-style with
5 x 5 kernels; EuroSAT 64 x 64, three blocks of 3 x 3 convolution, batch
norm, ReLU and 2 x 2 max pooling, then flatten and a dense head), one label
per chip, random splits. Stride, padding and receptive field are not
defined there, so they get explained as they come up.

**How our task differs:** we cut the chips ourselves, one window around
every labelled pixel, and the label belongs to the centre pixel. Each pixel
is still one sample, as for the MLP; the patch adds its surroundings.
Neighbouring windows overlap almost entirely (side-by-side 15 x 15 patches
share 93%), so random folds flatter a CNN even more than an MLP.

**Decisions so far:**

- Patches are cut on the fly from one scaled predictor grid, built from the
  pixel table by `cell_id` (same scaling as the MLP). All patches stored
  at once would take ~13 GB.
- The grid is padded by half a patch with 0, so edge pixels get full
  windows.
- Missing cells (sea, outside the study area, padding) are 0, plus a valid
  channel (1 = data). After 0-1 scaling, 0 alone would also mean "lowest
  value"; the alternative, filling with each variable's training mean, would
  hide the coastline from the network.
- `reprex_patches.py` shows it on a 5 x 6 made-up grid where every value
  is 10 x its cell_id: the centre of every patch is the pixel's own value.

Steps are in TODO.md (phase 4). Development data and random folds while
building: CNN scores are "does it learn" checks, not comparisons with the
MLP.

**`PatchDataset` (2026-12-02).** Two pieces in `data/batching.py`:

- `table_to_grid` puts the scaled predictors back on the grid by `cell_id`,
  with the valid channel last. It takes the whole pixel table, not one
  split: a training pixel's window also shows neighbours that are
  validation or test pixels. Only their predictors, never their labels; the
  future predictors exist everywhere anyway. Size on the real grid: 26
  channels x 1081 x 1329 in float32, about 150 MB.
- `PatchDataset` pads the grid and cuts windows with `unfold` (every window,
  as a view) plus indexing by row and column. Timed on a random grid of the
  real size, 300,000 samples, patch 15: 3.1 s per epoch with batches of 256,
  against 8.5 s for a loop of slices (the reprex's way); patch 25: 5.4 s
  against 12.9 s. Same patches either way. Each dataset pads its own copy of
  the grid (~150 MB each), affordable per fold.
- Tests on the reprex grid: hand-cut windows at a corner, the coast and the
  interior; every patch against numpy slicing for sizes 1, 3, 5, 7; a 1 x 1
  patch equals the MLP's features plus valid = 1. Ten deliberately broken
  versions (rows and columns swapped, off by one, placed by row order,
  padding with 1, scaler refitted, ...) all fail at least one test.

**`verify_batching.py` on the development data (2026-12-02).** Fold 1, patch 15:

- Grid 26 x 1081 x 1329, 149 MB; 39.2% of its cells hold a pixel. The
  empty cells are outside the study area (no sea inside it). Every pixel
  read back out of the grid by `cell_id` equals the scaler applied to the
  table. Scaled values run from -0.002 to 1.057: validation and test pixels
  slightly outside the training range, as for the MLP.
- 10.7% of pixels have at least one empty cell in their 15 x 15 window
  (lowest share of valid cells: 0.13). That is the study area's edge and
  the grid's border; the valid channel marks them.
- Every validation pixel's patch centre equals its MLP features exactly,
  with valid = 1, the same label and the same `cell_id`, in order.
- One epoch of the 110,866 downsampled training pixels, batches of 256,
  no model: MLP 0.2 s; patches 9, 15 and 25: 1.0, 1.4 and 3.7 s. Cutting
  patches is cheap; the CNN's own computing will dominate.

## Patch CNN: design (2026-12-03, agreed)

`reprex_cnn_layers.py` shows the building blocks on made-up numbers:

- A convolution output is the filter's weights times the 3 x 3 window,
  summed over all input channels, plus a bias (checked by hand).
- Pooling works on the feature maps the convolutions make, not on the
  predictors: it keeps the number of maps and shrinks each.
- **2 x 2 pooling suits even sizes; our patches are odd.** On 15 x 15 it
  gives 7 x 7, drops row 14 and column 14 (29 of 225 cells), and puts the
  centre pixel in the corner of its pooled block (7 rows kept above it, 6
  below). Not fatal (the network adapts to any fixed layout) but lopsided.
  **3 x 3 pooling with stride 3** gives 5 x 5, uses every cell, and its
  middle block is the 3 x 3 around the centre pixel. Needs patch sizes that
  are odd multiples of 3: 9, 15, 21, 27.
- Four ways to end the convolutions (64 maps of 15 x 15, dense layer of
  128): flatten with no pooling 1.84 M dense weights; 2 x 2 pooling 402 k;
  3 x 3 pooling 205 k; global average pooling 8 k but position lost, which
  doesn't suit a label that belongs to the centre pixel.

**Proposed first network**, in the course's block style:

1. Conv 3 x 3 (26 -> 32 channels, padding 1) + BatchNorm + ReLU: 15 x 15
2. Conv 3 x 3 (32 -> 64, padding 1) + BatchNorm + ReLU, then max pooling
   3 x 3, stride 3: 5 x 5
3. Flatten (64 x 5 x 5 = 1,600) -> dense (hidden_size) + ReLU + dropout ->
   one logit, as the MLP's head.

Constructor `(input_channels, patch_size, hidden_size, dropout)`; the
grid searches patch_size, hidden_size, dropout and learning rate. Kept for
later, if the CNN doesn't beat the MLP: feeding the centre pixel's own
values straight into the dense head; average instead of max pooling; an
MLP with hand-made focal means as a baseline.

The user chose the recommended settings. **`models/cnn.py`** builds it with
`nn.Sequential` blocks; 231,265 weights for a 15 x 15 patch (two-layer MLP
with 256 neurons: 72,705). Tests: one logit per patch for sizes 9, 15, 21;
shapes block by block; the weight count by hand; sizes 12, 13, 14 refused;
every cell of the patch reaches the logit (input gradients non-zero); every
weight gets a gradient; the layer order; and a run through `table_to_grid`,
`PatchDataset`, `batch_loader` and the unchanged `train_one_epoch` /
`predict_probabilities` on the reprex grid (the loss falls from 2 to 0.001).
Ten broken versions all fail a test. A missing ReLU was the one only the
layer-order test notices: the network still learns, because max pooling is
non-linear too.

Channels 32 -> 64 follow the usual doubling (VGG, Simonyan & Zisserman
2014, arXiv:1409.1556), whose reason is to keep the work per layer steady
as pooling quarters the number of cells. Here the doubling comes before the
one pooling step, so that reason holds only loosely; 32 -> 32 would halve
the dense layer. A candidate for the grid later, not now.

**How kernels learn: `reprex_cnn_learning.py` (2026-12-04).** Written to
clear up a mental-model gap: in image tutorials the image is the input,
and it is easy to read our burn map as the image. It isn't: the patch is
the predictors, and the label is the centre pixel's. The script's
docstring holds the big picture (image vs fire mapping, one pixel start to
finish, the future, the kernel as learned coefficients). The demo: a 60 x
60 made-up landscape where the burn log-odds are 30 x (3 x 3 mean dryness
- 0.5). A pixel's own dryness gives ROC AUC 0.63, its window's mean 0.92.
A one-kernel CNN on 3 x 3 patches starts from random weights (+-0.24),
takes one gradient step checked by hand (gradient = mean of (p - y) x
input value), and after 1,000 full-batch Adam steps has dryness weights of
about 3.3 in all nine cells (the rule's 3.33), elevation near 0 and
intercept -15.2 (rule: -15). sklearn's unpenalised logistic regression on
the same 18 values agrees to 0.002; a second seed ends within 0.02. The
valid channel is left out there: inside a full square it would only blur
the intercept.

## Patch CNN: first runs on the development data (2026-12-04)

Fold 1 of the random folds, patch 15, dense head 128, dropout 0.1,
learning rate 1e-3: the same split, scaling and downsampling as the MLP,
trained with the MLP's unchanged `fit()`.

**Speed on the laptop's CPU.** A probe on random patches: batch size
hardly changes the time per epoch (about 57, 58 and 71 s at 256, 1024 and
4096). For the MLP, small batches were slow because handing out a batch
cost more than the network's arithmetic; the CNN does about 100 times more
arithmetic per pixel, so that overhead disappears. 16 threads were no
faster than PyTorch's default 8.

**`walkthrough_cnn.py`** (5 epochs at batch 256): 48 s per epoch (434
weight updates; about a third of it is predicting the 101,426 validation
patches). Validation ROC AUC 0.812, 0.882, 0.891, 0.904, 0.902. A grid of
8 settings x 6 trainings (5 folds + the final retrain) would take 13, 32
or 65 hours at 20, 50 or 100 epochs per training.

**`compare_cnn_batch_size.py`** (30 epochs each, same starting weights):

| | batch 256 | batch 4096 |
|---|---|---|
| weight updates per epoch | 434 | 28 |
| seconds per epoch | 53 | 66 |
| validation ROC AUC, epoch 5 / 10 / 20 / 30 | 0.902 / 0.958 / 0.973 / 0.978 | 0.816 / 0.857 / 0.902 / 0.925 |
| best ROC AUC (epoch) | 0.979 (29) | 0.939 (28) |
| best average precision | 0.877 | 0.730 |

Per weight update the big batch learns more (each update averages more
pixels), but per epoch, and so per minute, 256 wins by far: it passes
4096's 30-epoch score by epoch 7. Batch 256 recommended for the CNN. The
validation log loss jumps around (0.14 to 0.65 at batch 256) while ROC AUC
climbs steadily, as for the MLP: another reason early stopping watches ROC
AUC.

**0.979 is too good to believe.** The two-layer MLP averages 0.918, and the
CNN's curve was still rising at epoch 30 while the training loss kept
falling. A check of the labels around each validation pixel (fold 1,
downsampled training pixels; `check_neighbour_labels.py`):

- 99.8% of burned validation pixels touch a burned training pixel. On
  average 5.1 of their 8 neighbours are training pixels, and 97% of those
  are burned.
- In the 15 x 15 window, 87% (burned pixels) and 82% (unburned) of the
  training pixels have the validation pixel's label.
- Neighbouring windows share 210 of their 225 cells.

So a validation patch is nearly a copy of a training patch with, almost
always, the same label: the leak predicted on 2026-11-24 ("A patch CNN
makes it worse"). On random folds the CNN is rewarded for recognising
places, and more epochs keep paying off. The epoch limit, patience and
grid search (which would favour bigger patches and more capacity) would
all be tuned to that. Consequence: no CNN grid search on random folds.

## One blocked fold: logistic regression, MLP and CNN (2026-12-04)

`compare_mlp_cnn_blocked.py`: fold 1 made of whole 50 km blocks
(`blocks.py`, placeholder size), so validation pixels sit a median 10 km
from the nearest training pixel (1 km on random folds). Same scaling and
downsampling. MLP: its best random-fold setting (256, 0.1, 1e-3), batch
4096, patience 30. CNN: patch 15, head 128, dropout 0.1, 1e-3, batch 256,
patience 10 (10 CNN epochs = 4,340 weight updates, more than the MLP's 30
x 28 = 840). Logistic regression (unpenalised, as in `verify_training.py`)
run separately on the same split.

| validation ROC AUC | random fold 1 | blocked fold 1 |
|---|---|---|
| logistic regression | 0.712 | 0.712 |
| MLP | 0.913 | 0.765 (best epoch 135, 6 min) |
| CNN | 0.979 (30 epochs) | 0.767 (best epoch 1, 10 min) |

By distance to the nearest training pixel (blocked fold 1):

| km | pixels | burned | logistic | MLP | CNN |
|---|---|---|---|---|---|
| up to 1.5 | 5,944 | 0.137 | 0.713 | 0.864 | 0.818 |
| 1.5-3 | 11,246 | 0.135 | 0.695 | 0.814 | 0.790 |
| 3-5 | 10,543 | 0.135 | 0.691 | 0.774 | 0.769 |
| 5-10 | 23,293 | 0.146 | 0.685 | 0.776 | 0.763 |
| 10-25 | 44,678 | 0.149 | 0.743 | 0.744 | 0.767 |
| over 25 | 6,075 | 0.066 | 0.740 | 0.603 | 0.571 |

- **Random folds hid most of what both networks seemed to learn.** The
  linear model, which can't memorise places, loses nothing; the MLP loses
  0.15 and the CNN 0.21. On held-out blocks the two networks tie.
- **The distance curve is memorisation, not easier pixels:** the logistic
  regression is flat with distance, the networks are not. (The 10-25 km
  reading below is revised by the five-fold entry that follows; the over-25
  km warning holds for the MLP: audit, 2026-12-07.) 10-25 km from
  training (44% of the validation pixels), the MLP equals the logistic
  regression (0.744 vs 0.743); the CNN is a little above (0.767). Over 25
  km both networks fall below it (a small bin with few burned pixels, but
  a warning about extrapolating to unfamiliar places). Even inside blocks,
  pixels within ~5 km of training still borrow from neighbours: the
  validation-side buffer d of the spatial-folds design is needed.
- **The CNN overfits from epoch 2.** Training loss 0.54 -> 0.19 over 11
  epochs while validation ROC AUC wobbles between 0.72 and 0.75, below its
  epoch-1 score of 0.767. The MLP climbs slowly, 0.733 (epoch 1) to 0.765.
- One fold, development data, provisional variables: differences of 0.01
  are noise. What is not noise: random-fold scores are not evidence for
  either network, and the MLP grid's CV 0.918 / test 0.928 are random-fold
  numbers (a pipeline check, not a result).
- Cost turns out lower than feared: with early stopping on blocked folds
  the CNN stopped after 11 epochs (10 minutes).

## Five blocked folds: logistic regression, MLP and four CNNs (2026-12-04)

`compare_models_blocked_cv.py`, overnight (30 trainings, 3.5 hours): the
blocked split of the entry above, all five folds (median distance to
training 10-12 km in every fold). MLP and logistic regression as above. CNN:
head 128, dropout 0.1, batch 256, at most 50 epochs, patience 10, with
patch 15 or 9 crossed with learning rate 1e-3 or 1e-4 (the lower rate to see
whether the epoch-1 peak was a step-size problem). Saved in
`runs/scratch_blocked_cv/`; section 3 of the script re-reads them without
retraining.

| validation ROC AUC | mean (sd), 5 folds | minus MLP, mean (sd) | folds above MLP | best epoch (median) | minutes per training |
|---|---|---|---|---|---|
| logistic regression | 0.704 (0.014) | -0.056 (0.018) | 0 | - | < 0.1 |
| MLP | 0.760 (0.018) | | | 135 | 4.4 |
| CNN patch 15, 1e-3 | 0.763 (0.024) | +0.003 (0.013) | 4 | 5 | 12.7 |
| CNN patch 9, 1e-3 | 0.768 (0.020) | +0.008 (0.011) | 4 | 3 | 4.3 |
| CNN patch 15, 1e-4 | 0.756 (0.022) | -0.004 (0.011) | 2 | 8 | 13.7 |
| CNN patch 9, 1e-4 | 0.761 (0.022) | +0.001 (0.011) | 3 | 3 | 4.4 |

By distance to the nearest training pixel: ROC AUC within each fold, mean
over folds (pixels and burned share: all folds together). Corrected
2026-12-07: this table first scored all folds' pixels pooled, which
distorts the over-25 km bin most (see the audit entry); the numbers in the
bullets below are the per-fold ones.

| km | pixels | burned | logistic | MLP | P15 1e-3 | P9 1e-3 | P15 1e-4 | P9 1e-4 |
|---|---|---|---|---|---|---|---|---|
| up to 1.5 | 28,855 | 0.146 | 0.697 | 0.826 | 0.871 | 0.855 | 0.869 | 0.825 |
| 1.5-3 | 54,886 | 0.145 | 0.696 | 0.798 | 0.831 | 0.815 | 0.832 | 0.797 |
| 3-5 | 51,827 | 0.142 | 0.705 | 0.780 | 0.794 | 0.787 | 0.797 | 0.775 |
| 5-10 | 115,614 | 0.136 | 0.704 | 0.771 | 0.765 | 0.769 | 0.765 | 0.761 |
| 10-25 | 229,589 | 0.135 | 0.715 | 0.744 | 0.734 | 0.747 | 0.721 | 0.749 |
| over 25 | 26,991 | 0.130 | 0.675 | 0.660 | 0.663 | 0.739 | 0.677 | 0.710 |

Scoring only validation pixels at least d km from training (the
validation-side buffer of NOTES 2026-12-02), mean over folds:

| d (km) | pixels kept | logistic | MLP | P15 1e-3 | P9 1e-3 | P15 1e-4 | P9 1e-4 |
|---|---|---|---|---|---|---|---|
| 0 | 100% | 0.704 | 0.760 | 0.763 | 0.768 | 0.756 | 0.761 |
| 2 | 94% | 0.705 | 0.756 | 0.756 | 0.763 | 0.749 | 0.756 |
| 3 | 89% | 0.706 | 0.753 | 0.750 | 0.758 | 0.743 | 0.753 |
| 5 | 78% | 0.706 | 0.748 | 0.742 | 0.753 | 0.733 | 0.749 |
| 10 | 55% | 0.706 | 0.736 | 0.728 | 0.744 | 0.715 | 0.742 |

- **The networks beat the linear model on every fold (by 0.056 on
  average); the CNN does not beat the MLP.** All four CNN variants are
  within 0.01 of the MLP, and their fold-by-fold differences from it (sd
  0.011-0.013) are as large as the means. The best, patch 9 at 1e-3, is
  +0.008 and above the MLP on 4 of 5 folds: a hint, not evidence.
- **Patch 9 is as good as patch 15, three times faster** (4 vs 13 minutes
  per training, the same as the MLP), **and better far from training**
  (10-25 km: 0.747 and 0.749 vs 0.734 and 0.721).
- **A lower learning rate does not cure the early peak.** At 1e-4 the best
  epochs are still early (median 3 and 8) and the scores are no higher. The
  CNN fits place-specific detail within a few epochs whatever the step
  size. Untried: more dropout, weight decay.
- **Early stopping picks the top of a noisy curve.** From one epoch to the
  next the CNN's validation ROC AUC moves with an sd of 0.011-0.020 (MLP
  0.004), and the best epoch sits about 0.02 above the mean of the epochs
  run. That optimism is as large as the differences between the networks,
  so validation scores cannot rank networks closer than ~0.02; the
  held-out test blocks give the honest number.
- **The distance curve holds over five folds.** The logistic regression is
  flat from 0 to 25 km (0.696-0.715); every network falls, from 0.83-0.87
  within 1.5 km to 0.72-0.75 at 10-25 km. The MLP, which sees no
  neighbours, falls too (0.826 to 0.744): neighbouring pixels have
  near-identical predictors and the same fire history, so fitting one is
  as good as fitting the other. The CNN window adds to it: patch 15 falls
  most (0.871 to 0.734 at 1e-3, 0.869 to 0.721 at 1e-4), gaining most near
  training and doing worst far from it.
- **Two fold-1 readings of the entry above, revised.** At 10-25 km the
  networks still beat the linear model, by 0.02-0.03 (fold 1 showed a tie
  for the MLP), except patch 15 at 1e-4 (0.721 vs 0.715). Over 25 km every
  model scores lower than at 10-25 km, the linear model too (0.715 to
  0.675), so these pixels are partly just harder. But the MLP falls
  further, below the linear model (0.660 vs 0.675), as fold 1 warned; so
  does patch 15 at 1e-3 (0.663). Patch 9 at 1e-3 stays above it (0.739).
  A small bin, filled unevenly by the folds (2,460 to 9,072 pixels, burned
  share 0.066 to 0.266): noisy. (Corrected 2026-12-07: from pooled scores
  this bullet first read "harder for every model, not a failure of the
  networks". The audit entry has this bin for more seeds and settings.)
- **d changes the ranking, and the curve does not level off by 10 km.**
  Raising d lowers every network and leaves the logistic regression
  unchanged. Patch 15 at 1e-3 is second at d = 0 and fourth from d = 3;
  patch 9 at 1e-3 leads at every d. The steepest fall is over the first
  3 km. Reference points for the real data: the pixels kept (89% at 3 km,
  78% at 5, 55% at 10), and that two CNN patches stop sharing cells only
  about one patch width apart (9 or 15 km).
- **For `cnn_patch.yaml` (the CNN path in `run.py`, TODO phase 4):** patch 9 rather than 15, batch 256,
  patience 10, at most 50 epochs (no training ran past 26). On blocked
  folds a CNN setting costs about 20 minutes (5 x 4), so a grid of 8
  settings is under 3 hours.
- Development data, placeholder 50 km blocks, provisional variables.

## Weekend additions: seeds, patch 3, CNN head and dropout, MLP grid on blocked folds (2026-12-05)

`compare_models_blocked_cv.py`, the 17 settings added on 2026-12-05 (85
trainings, 5.5 hours), on the same five blocked folds as the entry above.
Section 3 of the script prints everything below; the gaps by d are its d
table (3d) subtracted by hand, and 3f gives the best-epoch spike.

Training noise: one setting from three training seeds (starting weights,
batch order, dropout; same folds and pixels):

| five-fold mean ROC AUC | seed 1984 | seed 1985 | seed 1986 | sd of the five-fold mean | sd within a fold |
|---|---|---|---|---|---|
| MLP (256, 0.1, 1e-3) | 0.760 | 0.759 | 0.759 | 0.001 | 0.003 |
| CNN patch 9 (128, 0.1, 1e-3) | 0.768 | 0.771 | 0.767 | 0.002 | 0.006 |

CNN at learning rate 1e-3 (d = scored only at least d km from training):

| patch, hidden, dropout | ROC AUC | at d = 5 | at d = 10 | best epoch (median) | minutes per training |
|---|---|---|---|---|---|
| 3, 128, 0.1 | 0.759 | 0.744 | 0.731 | 7 | 1.1 |
| 9, 128, 0.1 | 0.768 | 0.753 | 0.744 | 3 | 4.3 |
| 9, 128, 0.3 | 0.769 | 0.747 | 0.731 | 9 | 5.5 |
| 9, 128, 0.5 | 0.761 | 0.744 | 0.731 | 6 | 4.9 |
| 9, 64, 0.1 | 0.763 | 0.743 | 0.729 | 9 | 5.1 |
| 9, 64, 0.3 | 0.768 | 0.749 | 0.737 | 7 | 4.5 |
| 9, 64, 0.5 | 0.772 | 0.757 | 0.745 | 4 | 4.4 |
| 15, 128, 0.1 (entry above) | 0.763 | 0.742 | 0.728 | 5 | 12.7 |

The `mlp_two_layer` grid on blocked folds (batch 4096, patience 30):

| hidden, dropout, learning rate | ROC AUC | at d = 5 | at d = 10 | best epoch (median) | minutes per training |
|---|---|---|---|---|---|
| 128, 0.1, 1e-3 | 0.757 | 0.747 | 0.738 | 123 | 2.1 |
| 128, 0.2, 1e-3 | 0.762 | 0.751 | 0.743 | 147 | 2.9 |
| 256, 0.1, 1e-3 (random-fold winner) | 0.760 | 0.748 | 0.736 | 135 | 4.4 |
| 256, 0.2, 1e-3 | 0.760 | 0.747 | 0.734 | 89 | 3.7 |
| 128, 0.1, 5e-4 | 0.757 | 0.749 | 0.742 | 146 | 3.1 |
| 128, 0.2, 5e-4 | 0.755 | 0.746 | 0.739 | 176 | 3.0 |
| 256, 0.1, 5e-4 | 0.752 | 0.742 | 0.732 | 94 | 3.6 |
| 256, 0.2, 5e-4 | 0.755 | 0.745 | 0.734 | 115 | 4.4 |

The CNN's lead over the MLP, by buffer d (mean over folds):

| d (km) | CNN patch 9 minus MLP, 3 seeds each | best CNN (9, 64, 0.5) minus best MLP (128, 0.2, 1e-3) | patch 3 minus MLP, 3 seeds |
|---|---|---|---|
| 0 | +0.009 | +0.010 | -0.001 |
| 2 | +0.007 | +0.009 | -0.002 |
| 3 | +0.005 | +0.007 | -0.002 |
| 5 | +0.003 | +0.005 | -0.003 |
| 10 | +0.004 | +0.002 | -0.005 |

- **Training noise is small.** Between seeds the five-fold mean moves
  0.001 (MLP) and 0.002 (CNN); one fold moves 0.003 and 0.006. What makes
  rankings uncertain is which places are held out (fold to fold) and early
  stopping, not the seed.
- **The CNN's lead holds with every seed but lives near training.** Patch 9
  beats the MLP by 0.008 to 0.012 with each seed (five-fold means). Fold by
  fold it is ahead on 4, 3 and 4 of the 5 folds (seeds 1984, 1985, 1986),
  and on 4 of 5 with the seeds averaged, fold 1 the exception. (Corrected
  2026-12-07: first written as 4 of 5 with each seed.) The lead shrinks to
  about 0.003 for pixels at least 5 km from training: what the CNN adds is
  mostly borrowed from nearby places, as the distance curve of the entry
  above suggested.
- **Early stopping flatters the CNN more than the MLP.** The CNN's best
  epoch sticks out 0.013 to 0.023 above the mean of the epochs just before
  and after it (median per setting; 0.017 over all CNN trainings); the
  MLP's 0.003 to 0.006 (0.005). The CNN's validation
  score therefore carries about 0.01 more optimism: as large as its whole
  lead. On this evidence the CNN is not shown to be better than the MLP.
- **Patch 3 = the MLP** (0.759 vs 0.760, and a little below it at every d):
  the eight direct neighbours add nothing. Whatever patch 9 gains needs
  the wider window.
- **A smaller head and more dropout change little.** Patch 9 settings span
  0.761 to 0.772 and the best epochs stay early (median 3 to 9): neither
  stops the CNN peaking within a few epochs. Hidden 64 with dropout 0.5 is
  top at every d, but by at most 0.005 over the default.
- **The MLP grid is flat on blocked folds** (0.752 to 0.762). Learning rate
  1e-3 is a little ahead of 5e-4 (all four 1e-3 settings >= 0.757, all four
  5e-4 settings <= 0.757). The random-fold winner (256, 0.1, 1e-3) is
  0.002 behind the best (128, 0.2, 1e-3), so the random-fold grid's choice
  survives; hidden 128 trains in half the time.
- Picking the best of six CNN settings and of eight MLP settings on the same
  folds flatters both "best" rows a little more (the winner's curse).
- Open question for the CNN, not run: a score free of early-stopping
  optimism, e.g. pick the epoch on half of a validation fold's blocks and
  score on the other half. The held-out test blocks give one at the end.
- Development data, placeholder 50 km blocks, provisional variables.

## Spatial folds: weighting instead of a cutoff (the user's question, 2026-12-07)

The question: instead of a cutoff at d km, down-weight pixels by their
distance.

**What the validation-side buffer does** (worth writing down, it is easy to
misread). Every validation pixel is predicted and its prediction saved. d
only decides which of them are *scored*: enter the ROC AUC that early
stopping, the grid search and the test result go by. Under d km from
training: predicted, not scored. At least d km: predicted and scored. No
pixel leaves training, and a validation pixel never trains the model in its
own round anyway. In code, `roc_auc_score(label[distance >= d],
probability[distance >= d])`.

**Two ways to weight:**

- Training side: down-weight training pixels near validation pixels in the
  loss (a soft version of blockCV's `cv_buffer`, which drops them). Not
  recommended. A down-weighted neighbour still leaks, only less; burned
  pixels, the scarce class, count for less near every block edge; the
  weight curve is another unknown, like d; and each round trains a
  differently weighted model, while the final model (whole pool, no
  validation blocks) has nothing to weight by.
- Validation side: weight each validation pixel in the score by its
  distance, from 0 next to training up to 1 further out. This is the soft
  version of our cutoff (which gives weight 0 below d and 1 above).
  Built in: `roc_auc_score(..., sample_weight=...)`, on the saved
  predictions, no retraining. Every pixel stays in the score, but the
  weights need a scale (where they reach 1), which is d in disguise; the
  guarantee weakens from "no scored pixel within d of training" to "less
  leak"; and it is less standard to report.

**Decided (user):** when spatial folds return (real data), consider both
repeated spatial cross-validation and weighted scoring, alone or together
(weighted scores averaged over repeats). Both need only what `run.py` (a)
saves: each prediction with its distance to training (TODO, spatial folds).

## Audit of the code and notes so far (2026-12-07)

Asked by the user while reviewing phase 4: look for bugs and drift across
everything. Four reviews (data package; models, training and `run.py`;
scratch scripts and the numbers in NOTES; docs), every finding checked
against the code or the saved files before it was kept. Fixed the same day,
except the `run.py` items, which go with the `run.py` work (TODO, "run.py
fixes from the audit").

**Clean.** `cell_id` lines up with x/y and with the future CSV's `ID`;
patches are centred on their own pixel and the right way round (2,000 real
pixels against their x/y neighbours: 0 mismatches in 49,541 cells); bands
are selected by name everywhere; no leakage (scalers fitted on training
pixels only, labels never on the grid, test pixels unseen until step (c));
seeds; early stopping restores the best weights; the metrics; the scratch
scripts match the package; every NOTES number reproduces from the saved
files, except those corrected below.

**The distance curve, per fold.** The five-fold distance table
(2026-12-04) scored all folds' pixels together, one ROC AUC per bin. Each
fold is a different model whose probabilities sit a little higher or lower
overall, so pooling ranks the burned pixels of one fold's model against the
unburned pixels of another's. That costs most where the folds fill a bin
unevenly: over 25 km, 2,460 to 9,072 pixels per fold, burned share 0.066 to
0.266. `compare_models_blocked_cv.py` (3c) now scores each fold, then
averages, as the d tables already did (so they stand). The table of
2026-12-04 is replaced by the per-fold one. The middle bins move up to
0.012 (the CNNs, upwards), and the pattern stands: the linear model flat,
the networks falling with distance. The over-25 km bin changes most:

| over 25 km, mean over folds | seed 1984 | seed 1985 | seed 1986 | other settings |
|---|---|---|---|---|
| logistic regression | 0.675 | | | |
| MLP (256, 0.1, 1e-3) | 0.660 | 0.662 | 0.653 | 0.657-0.686 (rest of the grid) |
| CNN patch 9 (128, 0.1, 1e-3) | 0.739 | 0.687 | 0.709 | 0.670-0.683 (head, dropout) |

- Every model is lower here than at 10-25 km, the linear model too (0.715
  to 0.675): partly these pixels are just harder.
- The MLP's lead over the linear model (+0.03 at 10-25 km) is gone with
  every seed and grid setting (-0.02 to +0.01): far from training it adds
  little or nothing.
- The default patch 9 keeps a lead with all three seeds, the other patch-9
  settings don't. Small and noisy: one to watch on the real data, not a
  result.
- With per-fold numbers the 10-25 km sentence of 2026-12-04 holds (patch
  15 at 1e-3 is +0.019 over the linear model; pooled, it looked like
  +0.007).

**Two sentences corrected in place** (marked "Corrected 2026-12-07"):
2026-12-04, the over-25 km bullet ("harder for every model, not a failure
of the networks"); 2026-12-05, patch 9 ahead "on 4 of 5 folds with each
seed" (it is 4, 3 and 4 of 5). Also "median 4 to 9" -> 3 to 9.

**The random-fold MLP grid ran into the epoch cap.** In
`runs/mlp_two_layer/cv_folds.csv`, 33 of the 40 folds ran the full 1000
epochs: all 20 at learning rate 5e-4 (best epochs 990-1000) and 13 of the
20 at 1e-3 (best epochs 708-1000). The MLPs were still improving when
stopped, so the grid compared settings at a fixed budget, which favours
the faster learning rate, and the final model's 990 epochs are the
winner's median best epoch, close to the cap. On random folds an MLP can
keep gaining by fitting its neighbours' near-copies; on blocked folds no
MLP came near the cap (best epochs at most 381). `mlp_single` and
`mlp_tapered` are not run yet.

**Aspect is circular.** `aspect_1km` runs from 1.4 to 357.5 degrees: 0 and
360 are both north, but min-max scaling treats aspect as a line, so
north-facing pixels land at both ends (0 and 1) and the network must learn
that they are alike. The usual fix: replace it with the sine and cosine of
the angle (eastness, northness), or drop it. For the real variable list
(TODO, real data; a comment beside it in `data.yaml`).

**Two departures from plan.md (2026-10-27), never logged.** Run folders:
the plan had `runs/<experiment>/<timestamp>/`, never overwritten; built as
one folder per experiment, `runs/<name>/`, replaced on a rerun when the
config says `overwrite: true` (every config so far) and refused otherwise.
Configs: the plan had dataclasses; built as plain dictionaries read from
YAML (`load_configs`), checked where it matters (a config's `name` must
match its file name). The overwrite risk is one of the `run.py` fixes.

**Fixed:**
- `table_to_grid` refuses missing predictor values (one would make every
  patch that shows the cell predict NaN; 254 rows of the future CSV have
  missing values) and `cell_id`s outside the grid (`cell_id` 0 would land
  in the last cell without an error).
- `compare_models_blocked_cv.py`: `results.csv` is written last, and on a
  rerun the predictions and history of trainings missing from it are
  dropped, so a crash between the writes can't mark a training done
  without its predictions. File names moved to section 0, so the imports,
  section 0 and section 3 run on their own (checked).
- Tests, 95 -> 123, each checked by breaking the code on purpose: the
  splits tests' made-up table now bunches its burned pixels, so an
  unstratified test set or folds (random or by position) fail (before,
  all passed), plus the test set and downsampling follow the seed and
  downsampling draws each pixel once; the test blocks follow the seed;
  `crop_to_grid` refuses another CRS or cell size, and keeps everything
  when the template is the same grid (the master-grid case).
- Docs: wrong numbers in scratch docstrings and the runbook; the glossary
  marks the buffer d and the U-Net as planned and points to where the loss
  and Adam are created (`new_model`); scipy declared in `pixi.toml` (used
  directly by `blocks.py`); a runbook warning about `overwrite`;
  `verify_blocks.py` described as the prototype it is (its own copies of
  the functions, not `blocks.py`).

**Nits, noted only:** log loss computed in float32 saturates for very
confident mistakes; `predict.py` will need `map_location` to load
GPU-trained weights on the laptop; PyYAML reads `1e-3` (no dot) as text,
so write `1.0e-3` or `0.001` in configs; GPU runs are not bit-for-bit
repeatable; the median of an even number of best epochs is rounded.

## CNN architecture: an ablation ladder (2026-12-08, agreed)

The user's question (2026-12-07): `PatchCNN` is one choice among many (pool
before block 2? more layers? another architecture or two?), and there is
no good reason to pick any particular few. Agreed answer: don't pick a
set of architectures; climb an **ablation ladder** on the CNNs. Add one
component at a time and keep it only if it beats the rung below. Each rung
answers one question about the data, and the final design is justified
step by step ("we added each part for a measured reason").

**Where to start: what the results so far point to.** The CNN's best
epoch comes early (3-9) and it overfits quickly; patch 3 is no better than the MLP;
patch 9 is at least as good as patch 15; its lead over the MLP sits near
training pixels (NOTES 2026-12-04, 2026-12-05). And most of `PatchCNN`'s
weights are in the first dense layer, where flatten gives every pooled
cell of every map its own weight: 73,856 of 100,193 (74%) at patch 9,
204,928 of 231,265 (89%) at 15. All of this suggests room to memorise
places, not a lack of capacity, so the ladder fills in below `PatchCNN`
before it goes past it.

| Rung | Model | Weights (patch 9, hidden 128) | What it adds to the rung below |
|---|---|---|---|
| reference | MLP (`FeedforwardTwo`, 256) | 72,705 | the yardstick: the pixel alone |
| 1 | focal means + MLP: the centre pixel's 26 values plus the patch mean of each channel | 79,617 | deferred to the real data (below) |
| 2 | centre + context: `PatchCNN`'s two blocks, global average pooling (each map -> its mean), plus the centre pixel's 26 values -> dense -> 1 | 37,985 (at any patch size) | the lowest CNN rung: learned patterns, but blind to where in the patch they sit |
| 3 | `PatchCNN` (built) | 100,193 | only the head: flatten, so it knows where a pattern sits (and can memorise places) |
| 4a | wider: the winner of 2 and 3 at patches 15 and 21; pool before block 2 if it is `PatchCNN` (block 2 then does 9x less work) | 37,985 / 231,265+ | how much of the surroundings to show |
| 4b | deeper: three blocks (32 -> 64 -> 128), global average pooling, centre | 120,289 | only if the models start to underfit (late best epochs, low training AUC) |

- **Rung 1 is deferred, not dropped** (the user: it only matters once the
  CNNs are settled and on the real data). A CNN beating the MLP shows that
  the surroundings help, but not how. If focal means (`terra::focal(fun =
  "mean")` as extra predictors) match the CNN, its gain was neighbourhood
  averages, and a simpler model does the same job. So rung 1 matters most
  exactly when the CNN wins (TODO, real data).
- **Rung 2 can retest patch size fairly.** Its weights don't grow with the
  patch, while `PatchCNN`'s first dense layer does (100k, 231k, 428k weights
  at 9, 15, 21). Patch 15 may have lost so far to the extra room to
  memorise, not to the wider view. If rung 2 gains from 9 to 15 or 21, a
  wider view helps, and pooling before block 2 (the user's idea) makes
  large patches cheap. At patch 9 it would leave block 2 a 3 x 3 map,
  mostly padding.
- **Rules for comparing rungs.** The same settings for every rung (learning
  rates 1e-3 and 1e-4; hidden size and dropout fixed), so differences come
  from the structure; only the winner's settings are tuned after. Honest
  scores: choose the epoch on half of each validation fold's blocks and
  score on the other half (the early-stopping bias, about 0.01, is as big as
  the CNN's lead), and also report pixels at least 5 km from training. Keep a
  rung only if it beats the one below by more than the seed noise (0.001 to
  0.002 on the five-fold mean, NOTES 2026-12-05).
- **Left off on purpose.** Residual networks (they make networks of tens of
  layers trainable; ours have two or three); attention and transformers
  (data-hungry); dilated convolutions (another way to widen the view, only
  relevant if 4a pays off, and pooling first is simpler). The U-Net is
  planned separately: a different way to deliver the same prediction
  (every pixel of a tile at once), not a rung.

**Rung 2: shapes and weights** (`manual_zone/scratch/reprex_centre_context.py`).
(batch, 26, 9, 9) -> block 1 (batch, 32, 9, 9) -> block 2 with its 3 x 3
max pooling (batch, 64, 3, 3) -> global average pooling (batch, 64) ->
side by side with the centre pixel's 26 values (batch, 90) -> dense 128 ->
1 logit. Blocks 26,208 weights (the same as `PatchCNN`'s), head 11,777.
Two choices for the class, recommended in the reprex, for the user to
confirm:
- Keep block 2's max pooling before the average, so the blocks are exactly
  `PatchCNN`'s and rung 2 -> 3 changes only the head. It also keeps
  `PatchCNN`'s rule (patch odd and a multiple of 3: at 11, the pooling would
  silently leave out the last 2 rows and columns).
- The centre pixel enters with all 26 channels: its 25 predictors are the
  MLP's input, and its valid value is always 1 (a harmless constant), so
  the model needn't know which channel is the valid one.

**Built the same day:** `CentreContextCNN` in `models/cnn.py`, with the
two recommended choices. `PatchCNN`'s blocks moved into
`convolution_blocks`, which both classes call, so they can't drift apart
(`PatchCNN` itself is unchanged: same layers, names and weights). Tests
123 -> 138: the shared CNN tests now run on both, plus the same blocks and
starting weights as `PatchCNN`, the head's layers, 37,985 weights at
patches 9, 15 and 21, and the centre pixel reaching the head directly.
Six deliberate breaks (centre one cell off, max instead of average,
block 2 without its pooling, no ReLU in the head, no patch-size check,
the centre left out) each fail a test.

**Open:** whether the ladder runs on the development data first or waits
for the real data (decide when integrating them; the user, 2026-12-08: the
real data have arrived). **Answered 2026-12-09:** on the real data
("Real data: review follow-ups").

## Real data: first look (2026-12-08)

`model_ds_2010_2024.csv` (3.6 GB; a temporary copy in `data/`, the source
is on the network drive, and the plan is to read from the source). Read
in 7 s with pandas' pyarrow engine: 1,713,120 rows, 130 columns, 1.8 GB in
memory, **no missing values**. Checked with throwaway scripts; to be
redone as a scratch script when the data are integrated.

**Columns.** 124 numeric predictors:
- 105 fire weather: fwi, ffmc, dmc, dc, isi, bui, dsr, each for the year,
  growing season, spring, summer and autumn, as mean, max and sum;
- vegetation: decid, evergreen, mixed, forest, wetland, unburnable,
  tcc_max, tcc_mean, tcc_min, tcc_sd;
- ysb_max, ysb_mean, ysb_min;
- terrain: Elevation, Aspect, Slope, tpi, flowacc, tci.

Also `NA_L3NAME` (text: 32 Level III ecoregions), `prop_burned`,
`burned01`, `PointID`, x, y. The development data's management variables
(frac_Critical, frac_Full, frac_Modified) are not in it, and several
names differ (elevation_1km -> Elevation, TPI_1km -> tpi, ...).

**The grid is 1.2 km, not 1 km.** Every step between distinct x or y
values is exactly 1,200 m: a regular grid of 2,306 rows x 2,281 columns
(5,259,986 cells), 32.6% filled, one row per cell. The file runs row by
row from the top, west to east. The CRS isn't stored in the CSV: Canada
Albers Equal Area, as the ABoVE products (the user).

**PointID is a running count, not a cell number.** Unique and increasing,
mostly in steps of 1, with gaps where points were removed. It doesn't
fit any rows x columns layout of this grid. So the `cell_id` the CNN needs
comes from x/y: row = (y_max - y) / 1200, column = (x - x_min) / 1200,
cell_id = row x 2,281 + column + 1, with PointID kept beside it. (Why
PointID can't stand in for cell_id: "Real data: integration" below.)

**Labels.** `burned01` = `prop_burned` > 0.5, strictly (the 86 cells at
exactly 0.5 are 0). Burned share 13.6% (232,778 pixels); `prop_burned` is
0 in 81% of pixels and between 0 and 0.5 in 5.4%.

**Other values:**
- `forest` is in percent (0.25 to 100, median 57). 24% of the rows are
  under 20%, so the mask was not "forest >= 20%" on this variable.
- `unburnable` is in percent (0 to 99.75, median 0): a predictor of cells
  that have data, not a validity channel.
- `Aspect` is in whole degrees, 0 to 360: 5,833 cells at 0 and 785 at 360.
- `ysb_min` and `ysb_max` are 100 in 88% of pixels.
- `flowacc` runs from 1 to 56 million (log before scaling).
- Whole numbers: tcc_max, tcc_min, ysb_max, ysb_min, Aspect, Slope.

**Patches stay mostly full.** The removed rows are cells without data on
the grid (valid = 0), as the sea and lakes were in the development data.
Share of valid cells in each data pixel's window:
- patch 9 (10.8 km): median 1.00; 63% of windows complete; 10th
  percentile 0.86; 1.0% under half;
- patch 15: 45% complete; 1.3% under half.

The same for burned and unburned pixels. The gaps sit mostly along the
domain and mask edges, and the valid channel covers them.

**Memory.** The full grid in float32, with 124 predictors + valid: 2.6 GB
(PatchDataset's padding copies it once more). That fits the laptop's 29 GB.

**Questions for the colleague:**
- Is 1.2 km the products' cell size, or the spacing of sample points over
  finer rasters?
- Which rule made the forest mask?
- What is `tci`?
- Does Aspect 0 also mean flat?
- What does ysb = 100 mean? (Already in the TODO.)
- Were the management variables dropped on purpose?

## Real data: integration (2026-12-08)

The real data replace the development data as the definitive data (the
user). `configs/data.yaml` now describes them; the old settings live on
as `configs/data_dev.yaml`, read only by the scratch scripts that produced
the numbers in these notes up to today. Those results get regenerated on
the real data and then deleted, with `data_dev.yaml` and the raster readers
(TODO, "Real data"). If speed ever needs a development set, it is a cut-out
of the real grid, set in the script that uses it, never in `data.yaml`.

**The colleague's answers.** Cell size 1.2 km, an even multiple of the
ABoVE cells; CRS ESRI:102001 (Canada Albers Equal Area); flat cells get
Aspect 90 (terra's `terrain()`); management variables dropped as poor
predictors; every pixel is forest (not water or rock), though `forest`
itself can be under 20%; ysb = years since the last burn; tpi = topographic
position index; tci = topographic convergence index, from flow
accumulation (like TWI). All predictors are used, as the team plans.

**The grid is fixed in `data.yaml`**, not worked out from each file:
cell size, the x of the first column's centres, the y of the top row's,
and 2,306 rows x 2,281 columns. Then `cell_id` = row x 2,281 + column + 1,
where column = (x - x_first_column) / 1,200 and row = (y_top_row - y) /
1,200, counted row by row from the top left like terra. A future file on
the same grid gets the same cell_ids, which `predict.py` and the CNN's
grid rely on. PointID rides along to link back to the colleague's files.

**Why cell_id, not PointID (the user's question).** The CNN needs each
pixel's address, not just a name: `table_to_grid` puts a pixel at position
cell_id - 1 of the flattened grid, so the cell to the east is always
cell_id + 1 and the one below always cell_id + 2,281. PointID is numbered
row by row too (the file is in cell order, and the east neighbour is always
PointID + 1), but over an irregular set of cells: along every row it rises
with the column, and it skips 740 stretches of 1 to 314 cells, most likely
the cells outside the domain's outline. Non-forest cells inside it are
numbered, then dropped with their rows. Rows hold different numbers of
numbered cells, so the step to the cell below takes 1,181 different values
(commonly 1,188 to 1,191, but also 1,478 and others): from PointID alone
there is no telling which pixel lies above or below. So PointID is a
pixel's name, cell_id its address (and our own outputs' join key). The
first PointID in the file is 65,998; the points before it are probably
domain cells north of our top row, none of them forest. In R this is the
step `terra::rast(df, type = "xyz")` does: x/y make the raster, an ID column
doesn't.

**`read_pixel_table` (data/grid.py) refuses rather than repairs.** Points
off a cell centre, outside the grid, or two on one cell; missing values;
columns not in the file; a name listed twice (e.g. the target as a
predictor). Each would otherwise pass silently: a point one column past
the edge lands on the next row's first cell, and a missing value spreads
to every CNN patch that shows the cell. The real file trips none of them:
its points sit exactly on the centres (largest offset 0.0 cells). Rows
come out sorted by cell_id, so the test set and folds don't depend on the
order of the file's rows. Predictors and target are float32, as the
rasters were, which halves the memory; x/y stay float64.

**Aspect becomes two components:** `aspect_east` = sin(Aspect) and
`aspect_north` = cos(Aspect), so 359 and 1 degrees end up close together.
Where Aspect is 90 and Slope is 0, both are 0 ("no direction"): 24,491
cells. There are 28,278 cells at exactly 90 degrees against about 5,300 at
each neighbouring degree, and 87% of them have slope 0. Slope 0 alone would
be the wrong rule: Slope is in whole degrees, and 589,988 cells have slope
0 but a real aspect (gentle slopes that still face somewhere).

**`run.py` reads the CSV**, via `load_pixel_table`. Runs on the development
data keep their results, but `--final-only` on them no longer loads (the
raster path is gone from `run.py`); `verify_run.py` has its own raster
loading for them.

**Checked on the real file** (`verify_read_pixel_table.py`): 1,713,120
pixels in 13 s, one per row of the file, cell_ids unique and in order;
the cell centres worked back from cell_id equal the file's x/y exactly;
values matched by PointID are unchanged; the flat cells sit at (0, 0) and
every other cell on the unit circle. The table takes 1.0 GB, but reading
peaks at 8.4 GB. Tests: 151 pass, and 12 deliberate breaks of the new
code (wrong cell_id rule, rows counted upwards, sine and cosine swapped,
each check removed, ...) were each caught.

**Three rectangular holes.** On the map of cells with data (section 6 of
the script) the domain is the right way up, Alaska at the top left, and
the lakes and other non-forest show as irregular gaps. But three holes
have straight edges:
- a square of exactly 150 x 150 cells (180 km), rows 494-643 and columns
  925-1074, lined up with the grid. 180 km is 6,000 cells of 30 m, so
  possibly one tile of a 30 m product;
- two tilted rectangles further south-east, completely empty, shaped like
  satellite scenes.

Most likely a tile or scene was missing in one source layer, and the rows
with missing values were then dropped. A question for the colleague
(TODO). Until filled, those areas have no training pixels and no
predictions, and the CNN sees their straight edges as no-data borders,
like a lake shore. If the colleague regenerates the file, the pixels under
any finished real-data run change: the audit item on `--final-only`'s
"data changed" check now matters.

## Real data: review follow-ups (2026-12-09)

**Everything from now on runs on the real data** (the user): rungs 2 and 3
included. No new work on the development data; safest to have no reference
to it. A square cut out of the real grid serves for quick tests if needed.

**A fourth straight-edged gap** (spotted by the user on `valid_cells.png`):
a notch in the domain's north-east edge, rows ~650-800, columns ~1400-1500.
Two straight edges meet at a right angle, with the tilted rectangles' tilt,
where the rest of that edge is ragged. It is open to the outside of the
domain, so the hole count in `check_data_holes.py` (enclosed patches only)
missed it. Most likely the same cause as the other three: a missing scene,
here at the domain's edge. Another question for the colleague.

**The colleague's scripts** (read-only, on Z: in
`EDF-boreal-burn-risk-map\Code`) answer most of the data questions:

- **`prop_burned`** (`Calculate burned area.R`): fire perimeters of
  2010-2024 (Canada's NFDB, Alaska's ALFD) rasterised on a 30 m grid as a
  count of fires; every 30 m cell with one or more fires counts as burned;
  `prop_burned` is the burned share of the 1,600 30 m cells in each 1.2 km
  cell. So it's the area burned at least once: a cell 20% burned in 2012
  and a different 20% in 2020 gets 0.4; the same 20% burned twice, 0.2.
  `burned01` = `prop_burned` > 0.5 is ours to keep or change (TODO).
- **ysb** (`Process standage.R`): 2010 minus the year of the last fire
  before 2010, on the same 30 m grid, 100 where no fire is on record (a
  code, not a cap: real values stop at 70). `ysb_min`/`ysb_max`/`ysb_mean`
  are the min, max and mean over the 30 m cells of each 1.2 km cell, so
  `ysb_mean` averages the 100s in. Counted before the label window: no
  leak. The data agree: burned pixels are no more recently burned than
  unburned (`ysb_min` <= 14 in 7.7% against 12.0%).
- **But the record differs across the border.** Alaska's ALFD goes back to
  1940 (ysb up to 70); for Canada the script reads only the NFDB 1972-2020
  file, so its record starts in 1972 (ysb up to 38). Values 39-70: 36,349
  Alaskan pixels, and 688 in Canada, all within 0.76 degrees of 141 W
  (Alaskan perimeters crossing the border). So ysb = 100 means "no fire
  since 1940" in Alaska but "since 1972" in Canada, and a high ysb tells the
  network "Alaska". The NFDB's update log (beside the files on Z:) lists
  older Canadian polygons, Yukon from 1946, NWT 1965, BC 1917, AB 1931, SK
  1945, but only the 1972-2020 and 2021-2024 files are there; even with the
  older ones, the record would start in a different year in each province.
  The colleague's answer: known, and the team chose to accept the
  different record lengths and the uncertainty. We work with it as it is
  (the user doesn't like it; capping at 38 stays an option).
- Fires in both databases (near the border) don't count twice: ysb takes
  the minimum over both, so the most recent fire; `prop_burned` takes the
  larger of the two fire counts and then only asks "burned or not" per
  30 m cell.
- For later: after min-max scaling, 100 sits 30 years past the oldest real
  value. A network can learn the jump; the alternative is a capped ysb
  plus a "burned on record" indicator.

**The master grid** (`EDF-boreal-burn-risk-map\GIS`, beside `Datasets`):
- `master_raster_grid.tif`: 1,200 m, ESRI:102001, 2,499 rows x 2,523
  columns, value 1 on 2,855,038 cells (the ABoVE core region). Its cells line
  up exactly with ours: our grid (the forest points' extent) is a window of
  it, 192 rows down and 112 columns in. So our `cell_id` is not terra's
  cell number on the master grid; switching `data.yaml` to the master grid
  would make it so, at 20% more empty cells (a decision, TODO).
- The colleague built it from the ABoVE domain shapefile's core region at
  30 m, aggregated by 40. `ABoVE_Study_Domain.tif` (the ABoVE reference grid
  download) is a different grid: 1,000 m, cell edges not aligned with ours.
- `master_raster_pointID.tif`: the same grid, holding a running count 1, 2,
  3 ... over its cells with a value, row by row. The CSV's PointID is that
  value minus 1 at every one of our 1,713,120 points (the CSV counts from
  0). This is why PointID can't be a cell number: cells outside the domain
  get no number.

**Three kinds of cell on our grid** (5,259,986 cells; from the CSV and
`master_raster_pointID.tif`):
- 1,713,120 with a row in the CSV: black on `valid_cells.png`;
- 995,593 inside the domain (they have a PointID) whose rows were dropped:
  not forest, and the four straight-edged gaps;
- 2,551,273 outside the domain, never numbered.
`valid_cells.png` shows the last two alike, in white. Told apart, all four
gaps turn out to be inside the domain, the notch included: data gaps, not
the domain's outline. The notch is a gap running on into the non-forest
beyond the tree line, so only its forested part shows as a notch.

## Settings: structure, grid and fixed (2026-12-11)

The user's question (2026-12-10): how many knobs do the MLPs, CNNs and
U-Net have, which of them change the structure, and which are searched in
the grid within a structure? Every setting is one of three kinds:

- **Structure**: the layers themselves. A change means a new class or a
  new experiment YAML, compared one at a time: the ladder for the CNNs;
  `mlp_single`, `mlp_two_layer` and `mlp_tapered` for the MLPs.
- **Grid**: the lists in an experiment YAML. `grid_settings` crosses them
  (like `expand.grid()`), and the best mean validation ROC AUC wins. Now:
  hidden size, dropout, learning rate; patch size joins for the CNN (TODO).
- **Fixed**: the pipeline around the model, the same for every setting so
  that comparisons are fair. Some were checked once in scratch (CNN batch
  256 against 4,096, 2026-12-04).

The line between structure and grid is a choice, not a rule: hidden size
changes the layers, yet it is searched, because it is cheap and nothing
argued for one value. Rule of thumb: a cheap setting with no reason to fix
it goes in the grid; an expensive one, or one that asks a question about
the data, goes on the ladder.

The U-Net column is a sketch (the user's `unet_burn_map_shapes.svg`), to be
settled in the U-Net plan. Its rows show why the U-Net is a separate plan
and not a rung: it changes the batching, the imbalance handling, the loss
and the prediction step, not just the layers.

Structure:

| | MLP | CNN | U-Net (sketch) |
|---|---|---|---|
| Depth | 1 or 2 hidden layers | 2 blocks (rung 4b: 3) | levels down and up (3 poolings in the sketch) |
| Width pattern | the same width twice, or the second halved (tapered) | 32 -> 64 maps | base maps, doubled at each level (32 -> 256) |
| Kernel | none | 3 x 3 | 3 x 3, two per level |
| Pooling | none | after block 2 (rung 4a: before) | 2 x 2, once per level |
| Head | one logit | flatten (rung 3), or average + centre (rung 2) | 1 x 1 convolution: one logit per pixel |
| Activation; normalisation | ReLU; none | ReLU; batch norm | ReLU; batch norm (probably) |
| U-Net only | | | skip connections; how it scales back up |

Grid:

| | MLP | CNN | U-Net |
|---|---|---|---|
| Learning rate | 1e-3, 5e-4 | 1e-3, 1e-4 for the ladder | to decide |
| Dropout | 0.1, 0.2 | in the head only | where, if anywhere |
| Hidden size | 128, 256 | the head's dense layer | none (base maps instead) |
| Patch or tile size | none | 9, 15, 21 (after rung 4a) | tile size |

Fixed:

| | MLP | CNN | U-Net |
|---|---|---|---|
| Batch | 4,096 pixels | 256 patches (scratch; no CNN config yet) | a few tiles |
| Class imbalance | downsample to 50/50 | the same | can't drop pixels inside a tile: weight the loss, or choose which tiles |
| Loss | `BCEWithLogitsLoss` | the same | per pixel, with a loss mask (cells without data; other folds' labels) |
| Early stopping | patience 30, max 1,000 epochs | patience 10, max 50 (scratch only) | to decide |
| Folds | random in `run.py`; blocked planned | the same | tiles kept inside blocks |
| Prediction | per pixel | per patch | overlapping tiles, stitched (a tile's edges see less) |
| All models | Adam; min-max scaling from the training folds; seed 1984 | | |

**Where to pool** (checked in PyTorch with 126 channels; 3 x 3 pooling,
stride 3; map size after the blocks):

| Order | Each output cell sees | Patch 9 | Patch 15 | Patch 27 |
|---|---|---|---|---|
| conv, conv, pool (built) | 7 x 7 cells | 3 x 3 | 5 x 5 | 9 x 9 |
| conv, pool, conv (rung 4a) | 11 x 11 | 3 x 3 | 5 x 5 | 9 x 9 |
| conv, pool, conv, pool (the user's) | 17 x 17 | 1 x 1 | 1 x 1, 2 rows and columns lost | 3 x 3 |

- Pooling has no weights: all three have the same 55,008 convolution
  weights. Where it sits changes what they see and how much work they do,
  not how many there are.
- Two poolings need a patch that is an odd multiple of 9 (9, 27, 45 ...).
  At 15 the second turns a 5 x 5 map into 1 x 1 and drops 2 rows and
  columns (what `check_patch_size` guards against for one pooling); at 9 it
  ends at 1 x 1, one number per map, close to rung 2's global average. Only
  worth it at patch 27 (32 km across), so it waits behind rung 4a.
- Pooling first saves less on the real data than on the development data.
  Block 1 (126 -> 32 maps, at full size) is two-thirds of the convolution
  work, so moving the pooling cuts the total by about 30% (12.3 -> 8.6
  million multiply-adds per patch at 15), against about 60% on 26 channels.
  "Block 2 then does 9x less work" (the ladder) still holds, for block 2.

**Kernel size: not searched.** Two 3 x 3 convolutions in a row see the same
5 x 5 as one 5 x 5 kernel, with fewer weights (18 against 25 per pair of
channels) and a ReLU between them; most CNNs since VGG (2014) use 3 x 3
only. A 5 x 5 kernel in block 1 would hold about 100,800 weights instead of
36,300. Patch size and pooling widen the view more cheaply.

**Maps per block: one check, not a grid axis.** The 126 -> 32 squeeze (TODO,
under rungs 2 and 3): if rung 3 loses to rung 2, rerun it with 64 maps in
block 1 and see whether the gap closes.

**Cost.** The grid now: 8 settings x 5 folds = 40 fits. Crossing it with 3
patch sizes x 2 widths x 2 kernel sizes: 480 CNN fits. On the real data an
epoch has three times the development data's batches (1,310 against 434 at
batch 256), and the first convolution is about five times larger; the time
per epoch is not measured yet. On the development data, hidden size and
dropout changed little, the MLP grid was flat (2026-12-05), and the CNN's
best epoch came early: overfitting, not a lack of capacity. So compute goes
to structure questions with an answer about the data (does the
neighbourhood help? how far?), not to fine-tuning.

**The user (2026-12-11):** the CNN structure as built (rungs 2 and 3) is
good enough to get on with; revise it later if an improvement can be had.
One CNN step before moving on: rungs 2 vs 3 at patch 9 on the real data,
which decides the CNN for `run.py`. Rungs 1, 4a, 4b and the tuning wait.
Then the U-Net plan, with the U-Net columns above as its checklist.

## A clean state: decisions, the data source, and the updated file (2026-12-11)

**Decisions (the user).**
- **Grid: `data.yaml` stays as it is.** It is the colleague's master grid,
  cropped to the points' extent: the same cells, 192 rows down and 112
  columns in. A point outside the crop would stop `read_pixel_table`, so a
  change can't pass unnoticed.
- **The file on Z: is the definitive copy.** Reading it from WSL is far too
  slow: 1 GB in 31 minutes (the drive reached through WSL's 9p bridge),
  against 1.3 s from `data/`. So runs read a copy in `data/`, made from
  Windows (Explorer keeps the source's modified time), and every read
  checks it first: `data/source.py` compares the copy's size and modified
  time with the source's (a lookup, not a read: about 3 s) and stops if
  they differ or the source can't be reached. "I'd rather things break than
  not notice if things diverge." `pixi run check-data` checks by hand; each
  run records the version it read in `data_file.txt`. The mount is gone
  after WSL restarts (runbook, "The data").
- **The development data go, without regenerating their results**: new runs
  of everything on the real data replace them. No code path, config, data
  file or run folder may refer to them; NOTES keeps its history, marked at
  the top by which data each entry used.
- **`overwrite: false`** in the MLP configs: an accidental rerun would
  delete a finished run.
- **ysb parked as delivered**: the colleagues run other models on the same
  data, and ours should stay comparable. Capping at 38 stays an option.

**`data/explore.py`** (`pixi run explore`, output in `runs/explore_data/`):
every column as the file has it, missing values counted rather than
refused; per column the range, percentiles, skewness and most common
value, with flags (skewed |skewness| > 2, a spike when one value holds over
5% of pixels, far outliers, missing values, constant); the columns checked
against `data.yaml`; predictor pairs with |r| >= 0.95; a histogram per
column; a map of which cells have a row. Rerun after every update of the
source. 1 min 43 s, 6.4 GB peak memory.

**First run, on the update of 2026-12-10:**
- **1,311,645 pixels, against 1,713,120 before: only cells with
  `forest` >= 20% are kept** (minimum now 20.06; before, 24% of rows were
  under 20%). The burned share rises from 13.6% to 16.6%; partly burned
  cells (`prop_burned` above 0 up to 0.5, counted unburned) 6.1%, before
  5.4%. `evergreen` shows a step at 20 for the same reason: where there is
  no deciduous or mixed forest, forest is about evergreen. Three of the four
  straight-edged gaps remain (the colleague: no tcc data there); their rows
  are dropped, so they are cells without a row, valid = 0 for the CNN.
- No missing values; the file's 130 columns are exactly those `data.yaml`
  uses.
- Skewed (12): mostly fire-weather maxima and DSR, the cover shares (decid,
  mixed, wetland, unburnable), `ysb_max`, `Slope`, `flowacc`. Spikes (11):
  the cover shares at 0, the three ysb at their code 100, `Slope`, `tpi`.
  Far outliers (24): mostly fire-weather maxima. Which of these get a log
  before scaling is still open (TODO).
- **252 of 7,503 predictor pairs have |r| >= 0.95, 66 of them >= 0.999. All
  35 mean-sum pairs (7 indices x 5 seasons) are exactly r = 1**: the sum is
  the mean times the season's number of days, the same in every cell. After
  min-max scaling (linear) each sum is an identical copy of its mean, so the
  network sees 90 distinct fire-weather inputs, not 105. Harmless for the
  fit, but variable importance would be shared between the copies. Annual
  and growing-season values are nearly the same too (r 0.999-1.000). This
  also eases the 126 -> 32 squeeze worry (TODO, rungs 2 and 3).

## Fire-weather sums dropped, 200 km blocks, the development data retired (2026-12-16)

**The `_sum` columns, checked on the real data.** In every pixel, `_sum` =
`_mean` x the days in the season x 15 years: annual 5,475 (365 x 15),
growing season 4,125 (275 x 15), spring and summer 1,380 (92 x 15), autumn
1,365 (91 x 15). The sum is the total of the daily values over 2010-2024,
the mean their daily average. Two more exact relations: the growing season
is spring + summer + autumn (March to November; `growing_sum` = the three
seasons' sums to 1e-7), and `annual_max` = `growing_max` in every pixel
(ISI: 99.98%), since the year's worst fire-weather day never falls in
December to February.

**The colleague's model** (`Model.qmd` and her report of 2026-12-11, on Z:
and in `manual_zone/lora/`): random forest, XGBoost, logistic and
elastic-net regression (tidymodels). The `_sum` columns are dropped and the
other 70 fire-weather columns replaced by their first 50 principal
components; `forest` and `ysb_min` dropped. Training: every burned pixel and
as many unburned, sampled evenly from the spatial folds. Blocks: 200 km
squares, 5 folds (fold 1 = the test set), assigned at random with burned
counts balanced (`blockCV::cv_spatial`). In her first PCA (around line 237),
`select(-any_of('_sum'))` removes nothing (`any_of()` matches whole
column names), so that PCA still has the sums; the final refit (`grepl`)
drops them.

**Decisions (the user):**
- **The 35 `_sum` columns are dropped** from `data.yaml`, as she does: after
  min-max scaling each is its mean again. 90 variables, so 91 CNN channels.
  The annual maxima and the growing-season columns stay: a network handles
  correlated inputs, and a PCA would be one more step to justify.
- **Blocks of 200 km**, her size, replacing the 50 km placeholder, so our
  folds are comparable with her models. Her size comes from
  `blockCV::cv_spatial_autocor` on the label raster (burned share and
  burned yes/no): an effective range of 99-173 km, moving with the sample
  size. Two caveats, for when the distance curve is read: the range of the
  label includes the broad fire-regime pattern that the predictors are
  there to explain, while what leaks in cross-validation is the part they
  don't, usually much shorter; and holding out whole regions tests
  prediction in new places, a harder question than ours (the same pixels,
  a new climate; NOTES 2026-12-02). So 200 km is on the safe side, as the
  team also says ("very conservative"). On our pixels (`blocks.py`, 5 folds,
  seed 1984):

  | Block size | Blocks with pixels | Burned share, 5 folds | Fold 1: median distance to training | >= 5 km | >= 20 km |
  |---|---|---|---|---|---|
  | 50 km | 1,216 | 16.6-16.7% | 10 km | 72% | 14% |
  | 100 km | 336 | 16.4-16.9% | 18 km | 85% | 45% |
  | 200 km | 103 | 15.1-18.2% | 34 km | 92% | 68% |

  About 20 blocks per fold at 200 km, so the burned share varies between
  folds and repeats (TODO, `run.py` (b)) matter most at this size; a
  distance cutoff d removes few validation pixels.
- **The forest >= 20% cut is intended**: the colleague's correction.
- **PointID's off-by-one** (the CSV from 0, her raster from 1): she suspects
  0- vs 1-based indexing too. No effect on us: positions come from x/y.
- **Calibration**: her report (p. 27) shows predicted probabilities above the
  observed burn rate in every bin, as training on 1:1 data does. The
  textbook correction (NOTES 2026-11-19) over-corrects her bins (0.447 ->
  about 0.14, observed 0.27). Decide from our own curves, once our runs
  exist (TODO).

**Step D: the development data retired.** The four development files in
`data/` and the run folders made from them (`dev_quick`, `mlp_two_layer`,
`scratch_blocked_cv`), plus two scratch-output folders from the previous
version of the real file (`scratch_read_pixel_table`,
`scratch_model_figures`), moved out of the repo to
`~/edf_dnn_retired_2026-12-16/` (gitignored, so not in git; the user deletes
it when happy). Deleted (in git history): `configs/data_dev.yaml`, the
raster readers `open_stack`, `crop_to_grid`, `to_pixel_table` in
`data/grid.py` with their 13 tests (169 -> 156), and
`manual_zone/reference/` (the geocomp-2025 code, ported). All scratch
scripts now read the real data through `load_pixel_table` or
`historical_table_path`, so the source check applies to them too.

**What the conversion turned up** (each scratch script rerun on the real
data, or its loading and setup sections where the full run takes hours):
- **Holes in the patches: 84.8% of pixels have at least one cell without
  data in their 15 x 15 window** (`verify_batching.py`; 10.7% on the
  development data). Only cells with forest >= 20% have a row, so lakes,
  wetlands and open ground leave many small holes, and the valid channel
  now carries real information. 24.9% of the grid's cells have data.
- **The square hole is filled** in the update of 2026-12-10; the two tilted
  rectangles and the north-east notch remain (`check_data_holes.py`).
- **Memory.** `verify_batching.py` peaked at 28.9 GB on this 29 GB machine,
  which most likely took WSL down on 2026-12-16 (helpers loading the table
  at the same time): it kept each validation patch's centre as a view
  (`patches[:, :, half, half]`), and a view keeps its whole batch alive, so
  every validation patch stayed in memory (19.3 GB). A `.clone()` keeps only
  the centre: peak 10.8 GB. `loop.py`'s predictions are new tensors, so
  training doesn't have this problem. Reading the table peaks at about 5 GB
  now (90 variables); a patch-CNN script at 9-10 GB. Run one real-data job
  at a time.
- **Random folds still leak, as on the development data**
  (`check_neighbour_labels.py`): 98.9% of burned validation pixels on
  random fold 1 touch a burned training pixel; 95.1% of the training
  pixels in a validation pixel's 3 x 3 window share its label.
- **`run.py` runs end to end on the real data** (`dev_quick`, random folds,
  20 epochs: about 2.4 minutes per fold). It empties the run folder before
  it reads the data, so with `overwrite: true` an unmounted drive deleted
  the previous run (TODO, audit fixes).
- After downsampling, 79 of the 90 scaled variables no longer reach both 0
  and 1 in the training pixels (`verify_normalise.py`): expected, since the
  scaler is fitted on the whole training fold first.
- Timings on the real data (laptop CPU): an MLP epoch at batch 4096 about
  6 s (`dev_quick`, 20 epochs per fold in about 2 minutes); a patch-15 CNN
  epoch at batch 256, 134 s (`walkthrough_cnn.py`: ROC AUC 0.883 after 5
  epochs on random fold 1, against the MLP's 0.853 after 20, the random-fold
  leak again); a patch-9 CNN epoch about a minute. An 8-setting CNN grid at
  patch 15 would take 36 hours at 20 epochs per training.

**`verify_blocks.py` on the real data, with the package's functions**
(it now imports `edf_dnn.data.blocks`; 2 minutes):
- 200 km blocks: 103 hold data (2 to 27,204 pixels each, median 15,128).
  At `test_fraction` 0.1 the test set is 9 blocks, 10.7% of the pixels,
  burned 19.2% (the pool 16.3%). Folds: 15-26 blocks, 227,556-248,021
  pixels, burned 14.9-18.6%. Fold 1's validation pixels: median 47 km
  from training (1.2 to 248); 97.4% of random-fold validation pixels have
  a training pixel one cell away.
- Validation pixels kept at d = 2, 5, 10, 20 km: 98%, 93%, 86%, 73%. At
  200 km a cutoff d removes few pixels; the distance bins now run to 50,
  100 km and beyond.
- Side by side (test 0.1): 50 km, 1,216 blocks, median 10.8 km to
  training, folds burned 16.6-16.7%; 100 km, 336 blocks, 20.4 km,
  16.4-16.9%; 200 km, 103 blocks, 39.6 km, 14.9-18.6%.
- **The seed doesn't change block splits.** `StratifiedGroupKFold` shuffles
  the blocks, then sorts them by the spread of their class counts (a
  stable sort) and deals them out greedily, so the shuffle only breaks ties
  between blocks with identical counts: with large blocks, never. Five
  seeds gave the same test set. Only a shifted block grid (`offset_km`)
  gives different splits, so repeated spatial cross-validation must rely
  on the shift, not on seed + r (TODO, `run.py` (b)). Random folds
  (`StratifiedKFold`) are unaffected.
- **The test set, shifting the 200 km grid by 0, 40, ..., 160 km:** at
  `test_fraction` 0.1, 8-10 blocks, 9.7-10.7% of the pixels, burned
  14.3-19.2%, and at the unshifted grid bunched in two regions (western
  Alaska and the south); at 0.2, 14-22 blocks, 19.5-21.3%, burned
  16.0-17.9%, spread over the whole domain. The colleague's test set is
  one of five folds, about 20%.

**`figures_folds.py`: where one round's pixels go** (fold 1 validates;
shares of all 1,311,645 pixels; whole 200 km blocks, so the shares are
close to, not exactly, the fractions):

| `test_fraction`, folds | Test | Validation | Training kept | Training dropped by balancing |
|---|---|---|---|---|
| 0.1, 5 | 10.7% | 18.2% | 23.1% | 48.0% |
| 0.2, 5 | 20.0% | 15.6% | 21.5% | 43.0% |
| 0.2, 4 | 20.0% | 19.5% | 20.2% | 40.3% |

- Validation is one fold of the pool (1/5 of 90% = 18%), training the
  other folds (72%) before balancing; balancing keeps the burned training
  pixels and as many unburned, about a quarter of all pixels.
- Going from 0.1 with 5 folds to 0.2 with 4 costs 13% of the kept
  training pixels (303,278 to 264,426 in round 1).
- Each fold is a scatter of blocks over the whole domain, not one region.
- In the shifted-grid figure the test set is cut once, on the unshifted
  grid, and stays put; only the pool is re-blocked. A proposal for the
  repeats in `run.py` (b), not yet decided.

**`test_fraction` 0.2 and 4 folds, the colleague's split** (the user,
2026-12-16). Her Model.qmd: `blockCV::cv_spatial(size = 200000, k = 5)`
makes 5 folds; fold 1 is the test set (`filter(fold == 1)`), folds 2-5 go
into `group_vfold_cv(..., group = fold, v = 4)`. So her "5 folds" are 1
test fold and 4 cross-validation folds, each about 20% of the pixels
(her text, "a 5-fold CV approach", says 5; the code runs 4). Ours:
`test_fraction: 0.2`, `n_folds: 4` in `data.yaml`.
- The same proportions, not the same blocks: blockCV deals her blocks to
  folds at random; ours cuts the test blocks first, then deals the pool's
  blocks into folds by their pixel and burned counts.
- 0.2 with 5 folds would match neither: five pool folds of 16%.
- Every split from now on, random or blocked, is 0.2 / 4. `runs/dev_quick`
  and the numbers in the scratch scripts' comments come from 0.1 / 5
  (TODO).

**`dev_quick` on the new split** (0.2 / 4 random folds, 20 epochs; a
plumbing check, not a result): cross-validation ROC AUC 0.846 +- 0.002
(folds 0.843-0.849), test 0.854, average precision 0.566; about 1.5 minutes
per fold. On 0.1 / 5 it was 0.852 and 0.858: a little less training data
per fold. `verify_run.py` passes on it.

**`compare_models_blocked_cv.py` set up for rungs 2 vs 3** (2026-12-16):
- Models: logistic, MLP, `cnn_p9` (PatchCNN, rung 3), `centre_p9`
  (CentreContextCNN, rung 2), then the three networks from seeds 1985 and
  1986. The 24 development-data models are in git history.
- Honest scores: each validation fold's blocks dealt into two halves
  (`assign_block_folds` with 2 splits). Half 1 is early stopping's; the
  predictions cover the whole fold; `roc_auc` is on half 2, and
  `roc_auc_stopping_half` on half 1. The logistic regression has no
  epochs, so its gap between the halves is what the halves differ by
  themselves; a network's gap beyond it is what early stopping added.
- Distance bins 0, 1.5, 3, 5, 10, 25, 50, 100 km and beyond; cutoffs d =
  0, 2, 5, 10, 20 km. A bin with one class in a fold has no ROC AUC.
- The resume check (`data_file.txt`) also compares `test_fraction` and
  `n_folds`. Only one fold's CNN grid (1.9 GB) is kept at a time.

**Logs before scaling, and `forest` dropped** (the user, 2026-12-16).
- What matters for a network is not a normal shape but that most pixels
  spread over the scaled range: min-max scaling is linear, so it keeps a
  column's shape, and a few extreme pixels setting the maximum squeeze the
  rest into a corner of 0-1. The measure used: the share of the 0-1 range
  the middle 98% of pixels fills (1st to 99th percentile over min to max).
  flowacc 0.05%, tpi 7%; then the FFMC maxima 28%, the DSR and ISI maxima
  31-36%, everything else 40% or more. Two clear cases, then a gap.
- `flowacc_log10` (log10; flowacc starts at 1) and `tpi_asinh` (asinh, the
  inverse hyperbolic sine: tpi has negative values; log-like for large
  values of either sign, nearly linear near 0) replace them, made on
  reading by `read_pixel_table` from `TRANSFORMED_VARIABLES` in
  `data/grid.py`, as aspect's components are. On the real data their middle
  98% now fills 57% and 40%. Fixed formulas, nothing fitted, so nothing
  leaks from validation or test pixels. A transformed value that isn't
  finite (a log of 0) is refused. Tests 157 -> 159, each new piece checked
  by breaking it on purpose (natural log for log10, no finiteness check,
  source column not read, explore's mapping removed).
- No squaring of the left-skewed columns: none is squeezed (the FFMC means
  fill 45% or more; the FFMC maxima are pinched at both ends by a few
  pixels; ysb's skew is its 100 code).
- `forest` = decid + evergreen + mixed exactly, in every pixel (checked).
  Dropped, as the colleague does. Evergreen's step at 20% is the file's
  forest >= 20% cut: a pixel with 20% evergreen passes on its own, one with
  less only with enough deciduous and mixed forest (12% of pixels have
  under 20% evergreen; their median decid + mixed is 51%).
- 89 variables, 90 CNN channels (PatchCNN 118,625 weights at patch 9 and
  249,697 at 15; CentreContextCNN 64,609). Everything run before this
  (`runs/dev_quick`, the figures, the scratch scripts' numbers) used 90.
- `explore.py`'s histograms now show columns data.yaml doesn't use in red
  with grey bars (the 35 `_sum` columns, `forest`); orange still means
  flagged. Its config check maps transformed names to their source columns.

**Overnight: `compare_models_blocked_cv.py` launched 2026-12-16 15:42** on
these 89 variables, 200 km blocks, test 0.2, 4 folds (log
`runs/scratch_blocked_cv.log`). Smoke test before (scratchpad copy, 2
folds, 1-2 epochs, 90 variables): every code path ran, 6.5 minutes, peak
memory 12.3 GB, about 0.75 minutes per CNN epoch at patch 9. Each half of
a validation fold holds only 8-19 blocks (123,621-147,692 pixels, burned
14-20%; counted 2026-12-17 from the saved predictions); in the smoke
test even the logistic regression scored 0.04 higher on half 2 than half
1, hence section 3c's comparison with the logistic regression's gap.

## Rungs 2 vs 3 on blocked folds: no CNN beats the per-pixel models (2026-12-17)

`compare_models_blocked_cv.py`, launched 2026-12-16 15:42; 39 of 40
trainings done by 01:09, the last (`centre_p9_seed1986`, fold 4) after a
Windows update restarted WSL (resumed 2026-12-17). Real data, 89
variables, 200 km blocks, test 0.2 (untouched), 4 folds; early stopping on
half 1 of each validation fold, ROC AUC on half 2. Figure:
`runs/scratch_blocked_cv/distance_curves.png`.

| Model | Half-2 ROC AUC, mean over folds (seeds 1984 / 1985 / 1986) | Mean over seeds | Best epochs (median) |
|---|---|---|---|
| logistic | 0.784 | 0.784 | - |
| MLP | 0.783 / 0.783 / 0.783 | 0.783 | 10-13 |
| rung 3, `cnn_p9` (PatchCNN) | 0.771 / 0.759 / 0.750 | 0.760 | 2-6 |
| rung 2, `centre_p9` (CentreContextCNN) | 0.773 / 0.742 / 0.727 | 0.747 | 2.5-8 |

- **The MLP adds nothing over the logistic regression** on blocks 50 km
  (median) from training: 0.783 against 0.784, in every fold within
  0.01. Whatever carries over between 200 km blocks, the linear model
  already has.
- **Neither CNN beats them**; both are lower by 0.01-0.04, and much less
  stable: the spread over seeds (sd within a fold, mean over folds) is
  0.005 for the MLP, 0.020 for rung 3, 0.033 for rung 2 (rung 2 on fold 1:
  0.617-0.731).
- **The distance curve crosses.** Within 5 km of training the CNNs score
  0.84-0.87 against the MLP's 0.82 and the logistic's 0.80; from 25 km out
  they fall below both (50-100 km: CNNs 0.71-0.72, MLP 0.76, logistic
  0.77). Only 4.3% of scored pixels lie within 5 km, 42% at 50-100 km. The
  CNNs' gain near training is borrowing (a window that overlaps training
  ground lets the network recognise the place), which is what blocked
  folds are there to discount; away from it they generalise worse.
- **Early stopping flatters the CNNs most.** The logistic regression
  scores 0.036 higher on half 2 than on half 1 (the halves differ by
  themselves). Beyond that, the half that chose the epoch is flattered by
  0.015 for the MLP, 0.013-0.043 for rung 3 and 0.019-0.066 for rung 2.
  On half 1 alone the CNNs (0.747-0.768) looked level with the MLP (0.761):
  without the split-half scoring they would have seemed as good.
- The CNNs peak early (median best epoch 2-8, several at epoch 1) and
  their validation curves are spiky (best epoch above its neighbours by
  0.016-0.051, MLP 0.006-0.009): fast overfitting to place.
- Rung 3 against rung 2: 0.760 against 0.747, inside rung 2's seed noise
  (sd of its mean over seeds 0.023): not separable.
- At a cutoff d every model loses a little (d = 20 km keeps 82% of pixels:
  logistic 0.784 -> 0.775, MLP 0.783 -> 0.771, the six CNN trainings
  0.754 -> 0.734 on average), the CNNs most.
- Caveats: the network settings come from the development data and the
  CNN settings were never tuned (learning rate 1e-3, dropout 0.1, hidden
  128, patience 10); halves of 8-19 blocks are noisy. "As configured", the
  window does not help; whether a regularised CNN could is untested.
- Our use is the same pixels under a future climate, not new places. A
  CNN's near-training gain may partly be place-specific memory of
  2010-2024 fires, which need not carry over to a different climate; the
  blocked score is the safer guide (discuss with the team).

## run.py on blocked folds, halves and repeats; resume; the CNN path (2026-12-17)

Decided by the user after the rung comparison: blocked folds replace random
folds in `run.py` entirely, with repeated spatial cross-validation; the MLP
grids and a regularised CNN grid run full-scale in the background; then the
U-Net decision.

**What `run.py` does now** (`make_splits`, `deal_folds`, `fold_split`):
- Test set: whole 200 km blocks (`hold_out_test_blocks`), as in the
  comparison: 262,251 pixels in 14 blocks. The pool's blocks are dealt into
  4 folds, each fold's blocks into two halves the same way.
- Early stopping watches half 1; the validation scores (`validation_*` in
  `cv_folds.csv`) are on half 2, with `stopping_half_roc_auc` (half 1)
  beside them for the gap. `cv_history.csv`'s per-epoch scores are half 1's
  (`stopping_half_*`).
- Repeats (`n_repeats: 3` in `data.yaml`): the pool dealt again on block
  grids shifted by 0, 67 and 133 km in x and y; the test set stays on the
  unshifted grid. Repeat 1 runs first for every setting (the plain blocked
  result is complete early). A setting is chosen on its mean over repeats x
  folds; the final model trains for the median of those best epochs.
- New files: `folds.parquet` (per repeat and pool pixel: block, fold, half,
  distance to the nearest training pixel); `splits.csv` is now cell_id,
  split (test / pool), block_id; `test_predictions.parquet` gains each test
  pixel's distance to the nearest pool pixel (median 33.6 km).
  `cv_predictions.parquet` stays lean (setting, repeat, fold as 16-bit
  integers); halves and distances join from `folds.parquet` by repeat and
  cell_id.
- `--resume`: an interrupted run continues in its folder, keeping the
  trainings in `cv_folds.csv`; it refuses if `config.yaml` or
  `data_file.txt` changed. The cv_ files are written under a temporary name
  and renamed, `cv_folds.csv` last, so a crash never leaves half a file or
  a half-saved training counted as done. `--final-only` now refuses a
  changed data file too.
- `hold_out_test_blocks` refuses a test_fraction that isn't one over a
  whole number (0.4 gave a 50% test set).
- Random folds (`hold_out_test`, `assign_folds`) stay in `splits.py` for
  scratch scripts only.

**The CNN path**: `prepare_inputs` (the scaler from the training pixels;
for a CNN also the scaled grid of every pixel's predictors, test pixels'
included, never labels) and `make_loader` (rows for an MLP, patches for a
CNN). `patch_size` and `weight_decay` join the grid where a config lists
them. The optimizer is now AdamW, Adam with decoupled weight decay
(Loshchilov & Hutter 2019); at weight decay 0 it gave bitwise the same
weights as Adam after 50 steps, so MLP runs are unchanged. Both CNNs now
refuse patches of the wrong size.

**Checks**: tests 159 -> 180, each new behaviour broken on purpose to see a
test fail (27 mutations, all caught). On the real data:
- `dev_quick` (1 setting, 20 epochs; undertrained, not a result): repeat 1
  folds as in the comparison (17-28 blocks, 45.6-55.3 km median distance);
  half-2 ROC AUC 0.769 / 0.812 / 0.797 / 0.766, half 1 0.733-0.780.
- Stopped on purpose mid-way through the second training, then `--resume`:
  it kept the first, ran the other 11 and the final model; `verify_run.py`
  (rewritten for the new files, with a step (c) section) passes throughout.
- `walkthrough_mlp.py` (now blocks and halves by hand) reproduces
  `dev_quick`'s repeat 1, fold 1 exactly: best epoch 11, 0.769 / 0.733, the
  same probability for each pixel.
- CNN smoke test (one training, 1 epoch, the real data): 1.2 min per epoch
  at patch 9, 3.1 min at 15; peak memory 8.4 and 9.1 GB.

**Repeats on the real data**:

| Repeat | Shift | Pixels per fold | Blocks per fold | Median distance to training | `dev_quick` half-2 ROC AUC (mean of 4 folds) |
|---|---|---|---|---|---|
| 1 | 0 km | 254,839-274,655 | 17-28 | 45.6-55.3 km | 0.786 |
| 2 | 67 km | 256,935-269,065 | 19-34 | 40.8-45.6 km | 0.757 |
| 3 | 133 km | 254,140-272,521 | 21-27 | 36.0-39.6 km | 0.749 |

- Each repeat re-deals the pool: 77% (repeat 2) and 71% (repeat 3) of the
  pool pixels change fold against repeat 1 (75% at random with 4 folds).
- The shifted grids' validation pixels sit closer to training (the
  unshifted test blocks cut the shifted blocks into smaller pieces), which
  alone would flatter them; yet they scored lower. Which blocks fall
  together matters more than the distance: the split's own luck is worth
  ~0.03 of ROC AUC here, the size of the gaps between models in the rung
  comparison. Hence the mean over repeats.

**The grids** (one run at a time, from a clean commit):
- `mlp_two_layer`: dropout widened to [0.1, 0.3, 0.5] (more regularisation
  may carry better to new places); 12 settings, 144 trainings, ~7 h.
  `mlp_single`, `mlp_tapered` unchanged: 96 trainings each, ~4 h each.
- `cnn_patch` (new): PatchCNN at patch 9, dropout [0.3, 0.5] x weight decay
  [0.01, 0.1] x learning rate [1e-3, 1e-4], hidden 128, batch 256,
  patience 10: 8 settings, 96 trainings, ~1.7 days (repeat 1 after ~13 h).
  Patch 15 would triple the cost per epoch (about a week for [9, 15]): it
  is rung 4a, once regularisation at 9 is known (the user can add it).

## One grid for every model; a faster machine (2026-12-17)

The user: every model searches the same three learning rates and three
dropouts, so no model wins by being tuned more than another; and the epoch
cap is only a cap, so set it high and let early stopping decide.

- **Every grid**: learning rate [1e-3, 5e-4, 1e-4] (the original spread;
  1e-4 was dropped only to save time on the development data) x dropout
  [0.1, 0.3, 0.5]. MLPs x hidden size [128, 256]; `cnn_patch` x weight
  decay [0.01, 0.1] at hidden 128 and patch 9. 18 settings, 216 trainings
  per config, 864 in all. `max_epochs` 1000 everywhere (`cnn_patch` had
  100).
- **Still model-specific**: hidden size; weight decay, on the CNN only (on
  the MLPs it would double their grids; worth adding if it helps the CNN);
  batch size (4096 pixels, 256 patches) and patience (30, 10), fixed.
- **Cost on the laptop, one run at a time**: an MLP training takes ~2.3 min
  at 1e-3 and 5e-4; at 1e-4 probably 5-10 min (50 at the cap), so ~14 h per
  MLP grid. A CNN training ~25 min (1.2 min per epoch, ~20 epochs; in the
  comparison the CNN peaked by epoch 8 at 1e-4 too), so ~3.8 days. About
  5.5 days in all. Check `epochs_run` for trainings at the cap, at 1e-4
  above all.
- **hansenws2** (network workstation: AMD Threadripper 7970X, 32 cores,
  256 GB RAM, NVIDIA RTX 4060 Ti; WSL 2 with Ubuntu already installed):
  256 GB lets runs go side by side (the laptop's 29 GB does not), and the
  GPU should speed up the CNN (the `cuda` pixi environment). Neither is
  measured yet: set up, time the CNN there, then decide. hansenws1 (2 x
  Xeon Gold 5218R, 384 GB) is the second choice: older, slower per core.

## Quiet mistakes the tests now catch (2026-12-17)

From the audit's list (TODO, run.py fixes): mistakes that would give
quietly wrong numbers, with no error and every test passing. None was in
the code: checked first on the code `mlp_two_layer` is running (each
setting's learning rate, dropout and width reach its optimizer and model;
both trainings downsample; the final model uses the median best epoch),
and `walkthrough_mlp.py` and `verify_run.py` had checked the pipeline by
hand. They guard the code from here on.

- `test_every_training_batch_runs_with_dropout_on` (`test_loop.py`):
  predicting switches the model to evaluation mode after every epoch;
  without `model.train()` at the start of `train_one_epoch`, epochs 2 on
  would train with dropout off. A forward pre-hook notes the mode of every
  batch.
- `test_run.py`: every training's optimizer and dropout layers get the
  values its row in `cv_folds.csv` names (a grid varying learning rate and
  dropout); the final model trains for the median best epoch (best epochs
  set by the test: median 2, mean 2.7, maximum 5) with the winner's
  learning rate and dropout; a fold and the final model train on every
  burned pixel and as many unburned ones.
- No test for logits (the user): a comment on each model's `return` that it
  returns a logit, the sigmoid being applied inside `BCEWithLogitsLoss`.

**Checks**: tests 180 -> 185. Each of 8 mistakes made on purpose, in a
throwaway copy of the code (never the folder the queued runs load), fails
a test: no `model.train()`; final epochs from the mean, or from a "median"
that is the maximum; learning rate or dropout ignored; every training
given setting 1; no downsampling in a fold, or in the final model. The
mean was in fact already caught by an older test; the other seven only by
the new ones.

**Found on the way** (TODO): `--resume`, like `--final-only`, doesn't
record the commit it runs on. The user: an edge case; meanwhile no code
changes in the main folder while a run is going.

**The running MLP grid so far** (`mlp_two_layer`, 41 trainings): learning
rate 1e-4 is far from the 1000-epoch cap (best epoch 62 on average, at most
204 epochs run, 3.7 min per training; 1e-3 2.3 min, 5e-4 1.9 min), so the
grid should take about 10 hours rather than 14.

## The results report and its package (2026-12-18)

**`reports/training_results.qmd`**: the user writes the text; Claude adds
facts to write around (`--talking points--`). Its tables and figures come
from `src/edf_dnn/report/` (the user's call: keep the `.qmd` for writing):
`runs.py` reads a run folder into numbers, `figures.py` draws them,
`sections.py` prints the markdown an `output: asis` chunk turns into the
page. Tests in `tests/test_report.py` on a made-up run folder; the metric
functions are checked against `compute_metrics`, so the report can't define
a metric differently from the run folders. A tab per model (ranked settings,
every training's score by setting, learning curves, one panel per learning
rate, the test set) and a tab per metric (definition from the glossary,
perfect and no-skill values, a figure, every finished model). The metric
figures show the finished model with the best cross-validation score, never
picked on the test set.

- `shifted_grid.png` removed with its section of `figures_folds.py`: it
  showed a 100 km shift (two repeats), the runs shift 0, 67 and 133 km. The
  report draws every repeat from a run's own `folds.parquet`; its repeat 1
  matches `fold_rounds_test0.2_folds4.png` block for block.
- **How different the repeats are, measured properly.** Fold numbers are
  arbitrary labels in each repeat, so "77% (repeat 2) and 71% (repeat 3) of
  the pool pixels change fold" (above, 2026-12-17) says little: a relabelled
  copy of the same split could score anything. Pairs instead: of the pixel
  pairs sharing a fold in repeat 1, 27% still share one in repeat 2 and 26%
  in repeat 3; two unrelated splits give 25%. The repeats are nearly as
  different as independent splits.
- **The halves differ by place, not by the epoch choice.** Fold by fold,
  half 1's ROC AUC minus half 2's runs from -0.04 to +0.06 and averages about
  0 (+0.005 `mlp_two_layer`, -0.007 `mlp_single` after 152 trainings): the
  optimism of picking the epoch on half 1 is too small to see.
- **FeedforwardTwo's test set** (the first finished model; setting 16,
  dropout 0.5, hidden 256, learning rate 1e-3, 14 epochs): ROC AUC 0.767
  (cross-validation 0.772), average precision 0.393 (no skill 0.176); the top
  10% of pixels by probability are 47.6% burned. At 0.5 it flags 28% of the
  pixels against 17.6% burned (27,011 burns caught, 46,726 false alarms);
  TSS 0.369 at 0.5, at most 0.392 (at 0.38), 0.37-0.39 from 0.3 to 0.5.
  Calibration: every bin burns about half as often as predicted; mean
  prediction 0.36. Hence Brier 0.167 and log loss 0.501, both worse than
  predicting the burned share everywhere (0.145, 0.465): a calibration
  problem, not a ranking one.
- Glossary: ROC curve, precision-recall curve and reliability diagram added;
  the average precision row's "about 0.14" (an old burned share) is now 0.17.
- Rendering into `reports/` writes `training_results.html` and a
  `reports/.gitignore` (Quarto's): new files, so the next run's
  `git_commit.txt` would say "uncommitted changes: yes". Test renders go to
  a scratch folder (`quarto render ... --output-dir`).

## Runs read the source on Z: directly (2026-12-21)

The user: point `data_dir` at the source, so there is one file and no copy
to keep in step ("save any future confusion").

- `configs/data.yaml`: `data_dir` = `source_dir`, the colleague's
  `Datasets` folder on Z:. `historical_table_path` already read the source
  itself in that case; it now also stops with the "Is the network drive
  mounted?" message when the file isn't there (`check_source_reachable`),
  rather than a file error from pandas. The mount is gone after every WSL
  restart, and a run can't start without it, as before (the copy was
  checked against the source on every read).
- `pixi run check-data` says "Runs read the source itself, and it is there"
  instead of "The copy matches the source".
- Reading the table (2.75 GB) from Z: on hansenws2: 1.2 min
  (`cnn_settling.py`'s `load_pixel_table`, 2026-12-21). The laptop took over
  an hour.
- `data_file.txt` records the path, so earlier runs say `data/...` and new
  ones `/mnt/z/...` for the same file. The report's `same_data_file` now
  compares size and modified time only, as the copy check does.
- `data/` keeps the copy: the four grids' saved configs name it, so
  `--final-only` on them reads it. A slow machine (the laptop) can go back
  to a copy with `data_dir: data` (runbook, "The data").

## The CNN's test drop; the CNN doesn't settle (2026-12-21)

`cnn_patch` (setting 6: dropout 0.1, learning rate 1e-4, weight decay 0.1,
final fit 2 epochs) has cross-validation ROC AUC 0.773 but test 0.700; the
MLPs lose 0.005-0.014. A first look, read only from `runs/`:

- **Its probabilities dropped, not only its ranking.** Mean test
  probability 0.16 against 0.33 in its cross-validation folds (setting 6:
  0.31-0.33 per repeat); `mlp_two_layer` 0.36 against 0.39. Recall at 0.5
  is 0.22 (setting 6's folds: 0.35-0.82); the only positive Brier skill of
  any model (+0.09), because its probabilities happen to sit near the
  burned share.
- **The same at every distance** from training (0.18 at 0-5 km, 0.14 at
  50-100 km; the MLP 0.39 and 0.33), so not the CNN's borrowing from nearby
  training pixels.
- **Not the code**: the final fit follows a fold's recipe; prediction runs
  in evaluation mode; batch norm's running statistics are saved with the
  best weights; `table_to_grid` picks variables by name, whichever table it
  gets.
- **Its scores jump from epoch to epoch.** Half 1's ROC AUC changes by 0.025
  from one epoch to the next on average (`mlp_two_layer` setting 16:
  0.005), and its recall at 0.5 jumps about (repeat 2, fold 1: 0.60, 0.24,
  0.57, 0.20 over epochs 1-4).
- **A wrong first reading, corrected the same day.** Half 1's ROC AUC at
  each fold's best epoch (0.766) against a fixed epoch 2 (0.741) seemed to
  say early stopping flatters the CNN by about 0.025. But half 1 is the
  half that chose the best epoch, so it wins there by construction. Half 2,
  which chose nothing, says otherwise on repeat 1 (the long run below), but
  not on every fold of repeats 2 and 3 (the random starts below).

**The long run** (`manual_zone/scratch/cnn_settling.py`, results in
`runs/scratch_cnn_settling/`, 70 min on hansenws2's GPU): setting 6 and
FeedforwardTwo's setting 16 trained 100 epochs without early stopping on
repeat 1's four folds, both halves scored every epoch.

- **The CNN peaks at epoch 2, then overfits.** Half 2's ROC AUC, mean of the
  four folds: 0.778 at epoch 1, 0.787 at 2, 0.770 at 3, 0.758 at 10, 0.732
  at 20, 0.752 at 100. Its training loss keeps falling (0.52 to 0.16): it
  learns the training places. On half 2, epoch 2 scores as well as or better
  than early stopping's epoch on all four folds of repeat 1 (best epochs 1,
  1, 11, 1). Other folds want more: see the random starts below.
- **It never settles.** Half 2's ROC AUC moves 0.016 per epoch at epochs
  2-10 and still 0.017 at 81-100; its mean probability swings between about
  0.05 and 0.6 throughout. FeedforwardTwo climbs for 20-40 epochs, then
  holds (0.005 per epoch, mean probability steady), its training loss
  levelling at 0.47.
- **Early stopping on half 1 helps the CNN little**: the epoch-to-epoch
  changes of half 1 and half 2 correlate weakly in ROC AUC (0.27), but
  strongly in mean probability (0.88): the level swings are the model's,
  everywhere at once, not the place's.
- **Check**: the CNN's first epochs reproduced cnn_patch's own trainings
  exactly (same GPU, same seed). FeedforwardTwo's did not (0.002 apart at
  epoch 1, more later): it ran on the laptop CPU, whose arithmetic differs.
- **Left open**: one final model is a noisy draw, and 0.700 may be a bad one;
  or the test blocks are a hard place for the CNN (its folds already run
  0.705-0.813, and it fails where the MLPs don't). Next: five random starts
  on every fold (`cnn_random_starts.py`).

**Random starts** (`manual_zone/scratch/cnn_random_starts.py`, results in
`runs/scratch_cnn_random_starts/`, 22 min on hansenws2's GPU): setting 6 at
the final fit's 2 epochs and FeedforwardTwo's setting 16 at its 14, each from
5 seeds (1984-1988) on all 12 folds, same training pixels; the seed changes
the starting weights, batch order and dropout. Half 2's ROC AUC:

| | CNN, 2 epochs | FeedforwardTwo, 14 epochs |
|---|---|---|
| Spread from the start alone (sd per fold, mean of 12) | 0.021 | 0.006 |
| Widest range on one fold | 0.613-0.742 (3-2) | 0.707-0.740 (3-2) |
| Spread of half 2's mean probability between starts (sd) | 0.12 | 0.016 |
| One start, mean | 0.757 | 0.768 |
| Average of the 5 starts' probabilities (ensemble) | 0.774 | 0.771 |

- **One CNN is a lottery**, in its ranking and more so in its probability
  level: a 0.12 swing between starts covers the test model's 0.16 against
  0.33 in cross-validation.
- **Averaging 5 starts fixes most of it**: the ensemble beats the starts'
  mean on all 12 folds (+0.017 on average), level with FeedforwardTwo, whose
  starts already agree (+0.003).
- **Two folds stay bad even averaged** (2-4: 0.691, 3-2: 0.697), like the
  test's 0.700: a single start on a place the CNN finds hard.
- **The 2 epochs may cost on some folds after all.** The run's early-stopped
  trainings (one per fold, mean 0.773) beat all five 2-epoch starts on 2-2,
  2-4 and 3-2, where early stopping ran 4-7 epochs (by 0.009-0.03 over the
  best start, 0.04-0.10 over the starts' mean), and on 3-4 at epoch 2 itself
  (luck). Over the 12 folds the run's rank among the starts averages 2.8 of
  5 (2.5 by chance): a hint that some places need more than 2 epochs, not
  proof.
- **Check, corrected**: seed 1984 did not reproduce the runs' half 1 at epoch
  2 (repeat 1, fold 1: 0.656 against 0.686). Not a bug: the runs score half
  1 after every epoch, and any pass over a DataLoader, even unshuffled,
  draws a number from torch's global random generator; `batch_loader`'s
  RandomSampler has no generator of its own, so from epoch 2 on the batches
  come in another order. Confirmed on that fold: with a validation pass
  between the epochs, seed 1984 gives the run's 0.6861 exactly; without,
  0.6562. The final fit, like this script, does not score between epochs.
- **Options, not decided**: a final CNN averaged over several starts (about 1
  minute on the GPU), reported as a second look at the test set chosen after
  the first; steadier training (lower learning rate, bigger batches, flipped
  and rotated patches).

## Five early-stopped starts: patience doesn't matter, averaging does (2026-12-22)

`manual_zone/scratch/cnn_patience_starts.py`, results in
`runs/scratch_cnn_patience_starts/` (about 18 h on hansenws2's GPU, 120
trainings): cnn_patch's setting 6 and FeedforwardTwo's setting 16, each from
5 seeds (1984-1988) on all 12 folds, same training pixels. Every training
ran until 100 epochs passed without a better half-1 score (101-449 epochs);
patience 10 and 30 were replayed inside the same training, and each
patience's predictions kept, so the 5 starts could be averaged pixel by
pixel. Half 2 chose nothing; the test set was not touched. Half 2's scores,
mean of the 12 folds:

| | CNN, patience 10 | 30 | 100 | MLP, patience 10 | 30 | 100 |
|---|---|---|---|---|---|---|
| One start (mean of the 5) | 0.765 | 0.762 | 0.762 | 0.769 | 0.770 | 0.769 |
| Spread from the start alone (sd per fold) | 0.021 | 0.024 | 0.023 | 0.005 | 0.007 | 0.007 |
| Average of the 5 starts' probabilities | **0.790** | 0.790 | 0.791 | 0.773 | 0.775 | 0.776 |
| Average precision, average of the 5 | 0.438 | 0.438 | 0.440 | 0.401 | 0.404 | 0.409 |
| Median epoch kept | 3 | 4 | 6.5 | 7.5 | 13 | 25 |
| Spread of the mean probability between starts (sd) | 0.087 | 0.088 | 0.083 | 0.021 | 0.023 | 0.024 |

- **Patience doesn't matter for the CNN**: waiting 100 epochs rarely finds a
  better epoch, and when it does, half 2 doesn't agree. Patience 10, the
  config's, is enough. The MLP gains a hair from waiting (0.773 to 0.776).
- **Averaged, the CNN beats the MLP**: higher on 10 of 12 folds (mean
  +0.017; lower on 1-1 by 0.015 and 3-3 by 0.001). In the grid search, one
  start each, they tied.
- **Averaging helps the CNN far more** (+0.025, against +0.004): its starts
  disagree, so their mistakes partly cancel; the MLP's starts already agree.
- **Stopping each start early matters**: 5 starts at a fixed 2 epochs
  (cnn_random_starts.py, above) averaged 0.774; stopped early on half 1,
  0.790, higher on 8 of 12 folds (−0.013 to +0.072). Each start peaks at its
  own epoch (1 to about 160).
- **One start is still a lottery**, in its ranking (sd 0.021) and its
  probability level (sd 0.087). Mean probabilities run 0.34-0.39 against
  16.6% burned: calibration is still to do.
- Against the colleague's XGBoost (cross-validation 0.776; average precision
  0.438 on her test set): the same range, on different folds.
- **Check**: seed 1984 reproduced the run's half-1 curve exactly on 11 of the
  12 CNN folds. On 2-4 it kept the same epoch and half-2 score (7, 0.736),
  but its later epochs drifted by up to 0.023: GPU arithmetic is not always
  repeatable. The MLP's original trainings ran on the laptop's CPU (within
  0.024-0.037).

**Next (plan drafted 2026-12-22): a final ensemble (option A).** The final
model can't stop early on the whole pool: no half 1 is left. So the
cross-validation models become the final model: for the chosen setting, 5
starts on every fold of every repeat (60 models), each stopped on its fold's
half 1, their test predictions averaged and scored once (a second look at
the test set, beside the single CNN's 0.700), and the same 60 models for the
future maps. The same recipe for every model. Not chosen: 5 starts on the
whole pool for a fixed number of epochs (the fixed-epoch ensemble lost
0.015), or holding back blocks of the pool to stop on (a new split, for
about what option A gives).

## Step (d) in run.py: the final ensemble (2026-12-22)

The user chose option A, with all 60 models and step (c) kept as a record
of what one model does. `train_ensemble` in `train/run.py`, also
`--ensemble-only` for a finished run folder:

- For the best setting (cv_results.csv's first row), on every fold of every
  repeat, `N_STARTS` = 5 trainings by the grid search's own recipe
  (`train_model_on_fold`, which `train_one_fold` now wraps), each stopping
  early on the fold's half 1 at the config's patience (CNN 10, MLPs 30:
  the long run found more patience doesn't help).
- Start *s* uses seed 1984 + *s* − 1 for the starting weights, batch order
  and dropout; downsampling keeps 1984, so every start trains on the same
  pixels, and start 1 is the grid search's training again (the log prints
  the two side by side).
- On each fold the starts' probabilities are averaged and scored on half 2
  (`ensemble_results.csv`); every model predicts the test set with its
  fold's scaler, and each test pixel's probabilities are averaged and scored
  once (`ensemble_test_results.csv`), with their sd beside them
  (`ensemble_test_predictions.parquet`): how much the models disagree, a
  possible uncertainty layer for the maps.
- Each training is saved in `ensemble/repeat<r>_fold<f>/` (weights, the
  fold's scaler, history, predictions), its scores last, so a stopped run
  started again trains only what is missing.
- Tests (9 new, 225 in all): start 1 = the grid search's training to every
  pixel; the starts train on the same pixels from different weights; early
  stopping sees only half 1 and no test pixel is trained on; the saved
  weights and scalers reproduce the test probabilities (mean and sd); the
  fold scores are the average of the starts on half 2; a crashed run resumes
  to the same files; unfinished cross-validation and changed data are
  refused; a CNN ensemble; `--ensemble-only` runs step (d) alone.
- **Real-data check** (one start per fold, on a scratch copy of
  `runs/cnn_patch`'s split and cv files; hansenws2's GPU, 21 min): start 1
  repeated the grid search's best epoch and half-2 ROC AUC on all 12 folds
  (2-4: 0.735 against 0.736, the fold whose later epochs also drifted in the
  long run). 1.3-3.2 min per CNN training, so about 2 h for 60; 74 MB of
  files per 12 models.
- **A look at the test set the check took by the way**: its summary scored
  the average of those 12 models (the grid search's own fold models) on the
  test set, ROC AUC 0.776, average precision 0.449, against the single final
  CNN's 0.700. Not planned (the check should have left the test set out);
  it decides nothing, since the recipe (60 models, 5 starts) was fixed
  before it, but it is a look, and goes on record beside the others.

## Checking step (d) before the long run (2026-12-22)

Every level of the nesting (repeat > fold > start) checked three ways
before the four `--ensemble-only` runs.

- **Tests that fail when they should.** Two new tests: each fold's saved
  scaler has the min and max of that fold's training pixels (6 folds, their
  minima differ); each start predicts its own fold's pixels with its best
  epoch's weights (best epoch = the history's first highest half-1 ROC AUC,
  epochs run = best + patience at most `max_epochs`, the saved predictions'
  half-1 ROC AUC = that epoch's). The CNN test now also rebuilds each fold's
  grid from its saved scaler and reproduces the test probabilities. Then
  step (d) broken five ways on purpose, each caught by its test: a scaler
  fitted with the validation pixels too, weights from one epoch after the
  best, starts that ignore their seed, the test set scaled by another
  scaler, early stopping on half 2. 227 tests pass.
- **`manual_zone/scratch/verify_ensemble.py`**: an independent re-derivation
  of every file step (d) writes, from the table and `folds.parquet` (not
  through `fold_split`), 20 checks plus section 8's summary checks. On a
  copy with folds 1 and 2's scalers swapped, it fails exactly the scaler
  check and both reload checks.
- **Real-data trial** (scratch copies, repeat 1's four folds, 2 starts, the
  summary switched off so no test score): FeedforwardTwo fresh (0.4 min per
  training on the GPU), the CNN resumed over the earlier check's start 1
  (start 2 only). 20 of 20 checks pass on both. Reloaded weights + the
  fold's saved scaler reproduce the saved predictions exactly; with the
  whole pool's scaler they would move by up to 0.2 (MLP) and 0.7 (CNN).
  The starts differ as expected: CNN best epochs 1/15, 1/20, 11/3, 1/1 and
  probabilities correlating 0.61-0.87 with start 1's; MLP 0.90-0.98.
- **Start 1 against the grid search**: the CNN equal on all 4 folds (same
  GPU). FeedforwardTwo 0.001-0.008 lower on all 4, best epochs far apart on
  flat curves (60 vs 27, 14 vs 74): its grid search ran on the laptop's CPU.
  All four lower is also what choosing a setting does: the winner's
  grid-search scores include its luck (best of 18 on half 2), and fresh
  trainings don't repeat the luck. The test set stays the honest score.
- **TF32 (found by the verifier).** On hansenws2's RTX 4060 Ti, PyTorch
  runs convolutions in TF32 by default (`torch.backends.cudnn.allow_tf32`,
  about 3 significant digits). A CNN pixel's probability then moves by up
  to 0.0025 with its batch (about 2% of pixels, those in the last, shorter
  batch); with TF32 off, 9e-8. The same batches always give the same
  answer. So a start's half-1 ROC AUC from its saved predictions (both
  halves predicted together) is up to 7e-6 from the history's (half 1
  predicted alone during training): predicting half 1 alone with the
  reloaded weights gives the history's to 9 decimals. Harmless here (tiny
  next to the starts' disagreement), and TF32 left on so start 1 still
  repeats the grid search; the verifier allows 1e-4 and requires the best
  epoch to be the nearest. To set explicitly in `run.py` some day, if
  predictions must not depend on batching (e.g. the future maps), or before
  runs on other GPUs.

## U-Net: decisions and plan (2026-12-22)

The user (2026-12-22), while the ensembles run: is the U-Net's structure
already set by the CNN, so that only the decoder is needed? Partly. The
building block is the CNN's (3 x 3 convolution, batch norm, ReLU), used
twice per level. But the U-Net goes deeper, works on tiles rather than
patches, replaces PatchCNN's flatten-and-dense head with a decoder (its own
weights, mirroring the encoder's shapes only) and skip connections, and ends
in one logit per pixel. The larger work is the pipeline around it (tiles,
loss mask, stitching), as `PatchDataset` was for the CNN. Below: what a
U-Net looks like here, the numbers behind the choices, eight decisions for
the user (each with a recommendation), and the steps. The numbers come from
`runs/cnn_patch`'s saved files and a toy U-Net on made-up input.

**The shape** (the user's sketch, `manual_zone/artifacts/unet_burn_map_shapes.svg`,
with our 90 channels: 89 variables + the valid channel):

```
encoder                                          decoder
64x64:  90 -> 16 maps  ------- skip ------->  16+16 -> 16 -> 1x1 conv -> 64x64 logits
   | pool 2x2                                   ^ upsample
32x32:  16 -> 32       ------- skip ------->  32+32 -> 32
   | pool                                       ^
16x16:  32 -> 64       ------- skip ------->  64+64 -> 64
   | pool                                       ^
 8x8:   64 -> 128   (the bottom: each cell sees most of the tile)
```

Pooling halves the map (like `terra::aggregate(fact = 2)`) and upsampling
doubles it again (`terra::disagg(fact = 2)`, followed by a learned
convolution). A skip copies each encoder level's maps across and stacks
them onto the decoder's at the same size: the bottom knows the landscape
around a pixel, the skips bring back the detail that pooling dropped.

**Numbers behind the decisions**

- The grid is 2,306 x 2,281 = 5.26 million cells, 24.9% of them with data
  (forest). A 200 km block is 166.7 cells across.
- Non-overlapping tiles over the whole grid, those with any data:

| Tile | Across | Tiles | Data share (median) | With a burned pixel | Burned share of a tile's data: median, 90th pct | Inside one block |
|---|---|---|---|---|---|---|
| 32 cells | 38 km | 1,991 | 0.74 | 73% | 0.038, 0.46 | 65% |
| 64 cells | 77 km | 543 | 0.68 | 86% | 0.072, 0.38 | 38% |
| 128 cells | 154 km | 151 | 0.62 | 90% | 0.080, 0.37 | 6% |

- Repeat 1 with fold 1 validating: 426 of the 543 64-cell tiles hold
  training pixels, and on average 36% of a tile's cells are labelled
  training pixels, the cells the loss would see. Burned pixels come in
  clusters (fires): most tiles hold a few, some are mostly burned.
- A toy U-Net with 3 poolings, at 64 x 64 (made-up input, CPU):

| | Weights | Multiply-adds per pixel | One output sees |
|---|---|---|---|
| PatchCNN (patch 9, hidden 128) | 118,625 | 3.7 million | 9 x 9 cells (10.8 km) |
| U-Net, maps 16 -> 128 | 463,713 | 48 thousand | up to 108 x 108 cells: the tile is the limit |
| U-Net, maps 32 -> 256 | 1,824,449 | 166 thousand | the same |

  A U-Net computes every pixel of a tile in one pass; PatchCNN recomputes
  the overlapping 9 x 9 window for every pixel. So a wide view is far
  cheaper per pixel with a U-Net than with a wider PatchCNN (rung 4a).

**Decisions (the user's), with recommendations**

- **D1, tile size: 64 cells (77 km).** A pixel near the centre sees about
  38 km each way, against PatchCNN's 5.4 km. 128 leaves about 150 tiles in
  all (few samples, 154 km of place to memorise); 32 sees only 19 km each
  way. The tile, not the network, limits the view (the network reaches 108
  cells), so tile size is the context setting.
- **D2, depth and width: 3 poolings (64 -> 8), 16 maps doubling to 128
  (464 thousand weights, 4x PatchCNN's).** PatchCNN overfit within a few
  epochs with 119 thousand; 32 -> 256 (1.8 million) only if 16 underfits.
- **D3, folds: tiles anywhere, with the loss masked to the training fold's
  labelled pixels.** Not "tiles inside one block" (TODO): of a fixed
  64-cell tiling only 38% of tiles fit inside a block. Labels are never an
  input, so they can only reach a model through the loss, and the mask
  keeps validation and test labels out. Other folds' predictors are
  visible as input, as for the CNN's patches near a block edge (NOTES
  2026-12-02, the buffer correction): predictors, not labels.
- **D4, imbalance: no balancing at first.** Unburned pixels can't be
  dropped from inside a tile. An unweighted loss gives probabilities at the
  real burned share, so no calibration step is needed (the MLPs and CNN
  run about 2x high from 1:1 training). The alternative, if it misses
  burned pixels: weight burned pixels about 5x in the loss
  (`pos_weight`, the other models' 1:1). Compared on ROC AUC and average
  precision, which don't depend on the probability level.
- **D5, prediction: overlapping tiles, stitched.** Tiles every 32 cells
  (half a tile); each pixel is taken from the tile where it sits in the
  central 32 x 32, so it sees at least 16 cells (19 km) on every side. The
  result is per pixel (cell_id, label, probability), so the metrics, halves,
  early stopping, steps (c) and (d), the report and the verify scripts work
  unchanged.
- **D6, upsampling: bilinear, then a 1 x 1 convolution** (fewer weights,
  and none of the checkerboard pattern a transposed convolution can leave);
  padding keeps every map at its level's size, so the output is the tile's
  size. Minor.
- **D7, the grid: as for every model.** Learning rate 1e-3/5e-4/1e-4 x
  dropout 0.1/0.3/0.5 (at the bottom level, the U-Net's only dense-like
  part) x weight decay 0.01/0.1, as `cnn_patch`: 18 settings, 216
  trainings. Tiles per batch and patience are set from the walkthrough's
  timing (step 6).
- **D8, augmentation: none at first.** Flipping or rotating tiles is the
  usual way to get more samples, but it changes what aspect's eastness and
  northness mean, unless those two channels are flipped or swapped with the
  tile.

**What to expect**

- In the comparison of rungs (2026-12-17), the CNNs' windows helped within
  5 km of training (borrowing) and hurt from 25 km out. Since then, the
  regularised CNN averaged over 5 starts leads the MLP (0.790 against
  0.773). Whether that lead holds far from training is not known yet
  (step 0).
- A wider view is also more room for place memory: where 2010-2024's fires
  were, which need not carry over to a future climate (the team question,
  2026-12-17), more so at 77 km than at 10.8 km.
- About 430 tiles per training: fast overfitting is likely, as for the
  CNN, and averaging starts (step d) will probably matter again.
- The U-Net is all convolutions, so TF32 (TODO) matters more: decide it
  before step 6.

**Steps** (the CNN's order; each one reviewed by the user before the next)

0. Free, once the ensembles finish: ROC AUC by distance to training for
   the CNN and MLP ensembles, from `ensemble_predictions.parquet` and
   `folds.parquet`'s `distance_km`. If the CNN's lead is only near
   training, reconsider the tile size (D1) before building.
1. `reprex_unet_tiles.py` (scratch): tiles by hand on a made-up grid of two
   blocks: cutting tiles every few cells, the input (predictors + valid
   channel), the label tile and its mask (no data, other folds), and
   stitching predictions back so each pixel comes from its most central
   tile.
2. `reprex_unet_layers.py` (scratch): one level down and up on made-up
   numbers: 2 x 2 max pooling, bilinear upsampling, the skip, the shapes,
   and which input cells move one output (the receptive field).
3. `data/`: a tile dataset and the stitching, with tests.
4. `models/unet.py`: the U-Net, with tests (output the tile's size; a
   pixel's output moved only by cells within reach), registered with the
   other architectures.
5. `train/loop.py`: the masked loss and a tile prediction path that
   returns one row per pixel, with tests (a masked pixel never moves the
   weights).
6. `walkthrough_unet.py` (scratch): one fold on the real data on the GPU,
   a few epochs, timed; half-2 ROC AUC beside the MLP's and the CNN's on
   the same fold. Sets tiles per batch, patience and the time for a grid.
7. `run.py`: the tile path (no downsampling), `configs/experiments/unet.yaml`,
   tests (no validation or test label in any loss mask; each validation
   pixel scored once); then the grid and its ensemble, from a clean commit.

Along the way: glossary (U-Net, skip connection, upsampling, tile, loss
mask, receptive field), `repo-description.md`, runbook.

## The ensembles' results, step 0, and a U-Net prototype (2026-12-22)

**The four ensembles** (`--ensemble-only` from commit 3f4b579, clean tree;
`verify_ensemble.py`: 30 of 30 checks on each). 60 models each; the test
set scored once, the planned second look (the first: step (c)'s single
models).

| | Cross-validation, 5-start average | One start | Test ROC AUC | Test average precision | Step (c)'s single model on the test set |
|---|---|---|---|---|---|
| PatchCNN | 0.789 | 0.765 | 0.778 | 0.456 | 0.700 |
| FeedforwardTwo | 0.775 | 0.770 | 0.761 | 0.384 | 0.767 |
| FeedforwardTapered | 0.773 | 0.768 | 0.764 | 0.388 | |
| FeedforwardSingle | 0.768 | 0.767 | 0.755 | 0.371 | |

The CNN's start 1 repeated the grid search on all 12 folds; the MLPs' on 1
or 2 (their grid searches ran on the laptop's CPU). The averaged CNN beats
its typical single start on every fold.

**Step 0 of the U-Net plan: where the CNN leads** (`distance_curves_ensembles.py`,
`runs/scratch_unet/distance_curves.png`). ROC AUC on half 2 by distance to
the nearest training pixel, 5-start averages, all 12 folds:

| Distance | Share of pixels | FeedforwardTwo | PatchCNN | CNN minus MLP | Folds the CNN leads |
|---|---|---|---|---|---|
| 0-5 km | 6% | 0.821 | 0.872 | +0.051 | 12 of 12 |
| 5-25 km | 22% | 0.796 | 0.825 | +0.029 | 12 of 12 |
| 25-50 km | 26% | 0.771 | 0.783 | +0.012 | 9 of 12 |
| 50-100 km | 38% | 0.762 | 0.767 | +0.006 | 8 of 12 |
| 100+ km | 8% | 0.760 | 0.773 | +0.013 | 6 of 12 |

Regularised and averaged, the CNN no longer falls behind far from training
(it did in the comparison of rungs, 2026-12-17), but most of its lead is
within 25 km: the window helps most where it overlaps training ground.

**U-Net prototype** (`prototype_unet_folds.py`, results in
`runs/scratch_unet/`, summary by `summarise_unet_prototype.py`). A
self-contained U-Net (as `reprex_unet_layers.py`) with the plan's tiles,
loss mask and stitching (as `reprex_unet_tiles.py`), checked first on a
made-up grid (stitching gives back every cell once, the label raster holds
training labels only, masked cells never move the weights). Repeat 1's four
folds, `runs/cnn_patch`'s split, the fold's scaler, early stopping on half
1 (patience 20), scores on half 2; the test set never read. Base: the
plan's recommendations (tile 64, 16 maps, learning rate 1e-3, weight decay
0.01, dropout 0.1, unweighted, 16 tiles per batch); then one change at a
time. 44 trainings in about 35 minutes on hansenws2's GPU.

- **Cheap.** 0.9 s per epoch (1.4 s at 32 maps), 0.5-1 minute per
  training; about 1 minute per fold to build the grid. PatchCNN: 1.5-3.5
  minutes per training.
- **It learns, level with the others on these folds.** Averages of 3
  starts, half 2 (the MLP's and CNN's from their ensembles' starts 1-3):

| Repeat 1, 3 starts averaged | ROC AUC | Average precision | Mean probability (16.9% burned) |
|---|---|---|---|
| FeedforwardTwo | 0.791 | 0.438 | 0.360 |
| PatchCNN | 0.790 | 0.443 | 0.328 |
| U-Net, tile 64, 16 maps (the plan) | 0.783 | 0.425 | 0.197 |
| U-Net, tile 64, 32 maps | 0.790 | 0.444 | 0.170 |
| U-Net, tile 32, 16 maps | 0.792 | 0.422 | 0.183 |

  Repeat 1 is where the MLP does best: there the CNN only ties it (0.790
  against 0.791), against a lead of 0.014 over all 12 folds. So these
  folds can't say whether a U-Net would lead overall.
- **Its probabilities come out at the real level (D4 confirmed).** Mean
  0.17-0.20 against 16.9% burned, where the MLP and CNN, trained 1:1, give
  about twice that. Single starts vary (0.06-0.35 per fold), their average
  doesn't. Weighting burned pixels 5x (one start): no better ranking (0.770
  against 0.766), probabilities 2.8x too high.
- **It doesn't settle either.** Half-1 ROC AUC jumps 0.018-0.029 from
  epoch to epoch (CNN 0.025, MLP 0.005); single starts on one fold span up
  to 0.09 (fold 4: 0.700-0.792). Averaging starts (step (d)) matters as
  much as for the CNN.
- **Learning rate 1e-4 is clearly worse** (0.714, one start): the noisy
  half-1 curve stops it within 8-25 epochs, before it has learnt much.
- **Tile 32 and 32 maps: small gains, not settled.** Each beat the plan's
  base on 3 of 4 folds, by 0.009 and 0.007 on the 3-start average: inside
  what 4 folds can separate.
- **No near-training jump like the CNN's.** By distance (repeat 1, 3
  starts): within 5 km the U-Net scores 0.830 (tile 32: 0.844), the MLP
  0.838, the CNN 0.869; beyond 100 km 0.778-0.802 against the MLP's 0.791
  and the CNN's 0.777. Four folds and small bins: a hint only.

**Updated recommendations for the plan's decisions** (for the user):
- D1 and D2: rather than choose now, put tile size (32, 64) and maps (16,
  32) in the grid. Trainings are cheap, and both questions then get all 12
  folds.
- D4: unweighted, confirmed.
- D7: learning rate 1e-3 works and 1e-4 doesn't. Every grid so far has had
  1e-3/5e-4/1e-4 (the user, 2026-12-17); at these costs keeping all three
  is harmless. Patience 30, as the MLPs' (seconds per epoch).
- Grid size: 3 learning rates x 3 dropouts x 2 weight decays x 2 tiles x 2
  widths = 72 settings, 864 trainings, about 10 hours; without the weight
  decay axis 36 settings, about 5 hours. Its ensemble (60 models) about 40
  minutes.
- The prototype's code (tiling, model, masked loss, training with early
  stopping, stitched prediction) is a working draft for steps 3-5; `run.py`
  would add the tile path to its split, fold, scaler and ensemble
  machinery. TF32 (TODO) to decide first: the U-Net is all convolutions.

**The user's decisions (2026-12-23):**
- Tile size (32, 64) and maps (16, 32) go in the grid; the grid can grow
  further if needed, since trainings are cheap.
- Unweighted loss, no balancing (D4). The user will read up on why that is
  fine; the short case: ROC AUC and average precision depend only on the
  ranking, which balancing barely changes (weighting gave no ranking gain in
  the prototype); a tile can't drop its unburned pixels anyway; and
  unbalanced training leaves the probabilities at the real burned share
  (0.17-0.20 against 0.169), where 1:1 training doubles them.
- Learning rates 1e-3/5e-4/1e-4, to be widened if needed.
- Patience 30, to be raised if it proves too short.
- The full grid (72 settings, about 10 hours) is fine.
- Still open, to settle once the U-Net has progressed: TF32 (before any U-Net
  package code), the `print_ensemble` report piece, the quoted values in both
  reports (before colleagues see them again), the U-Net report figure.

## U-Net in the package: plan (2026-12-23)

Moves the prototype (`manual_zone/scratch/prototype_unet_folds.py`) into
`src/edf_dnn`, so `run.py` runs the U-Net like the other models: the same
split, folds, halves and scalers, grid search, steps (c) and (d), files and
checker. Settings as the user decided (end of the previous entry).

**The principle:** the U-Net goes in where the CNN did. Its predictions come
out as one row per pixel (cell_id, label, probability), so everything after
them (metrics, halves, the cv_ and ensemble files, the report,
`verify_ensemble.py`) works unchanged. The MLPs and the CNN must give the
same numbers as before, to the last digit: their tests stay as they are and
must pass.

**What changes**

| Where | Change |
|---|---|
| `train/loop.py`, `choose_device` | TF32 set explicitly: convolutions in TF32, matrix products in full float32 (`torch.backends.cudnn.conv.fp32_precision = "tf32"`, `torch.backends.cuda.matmul.fp32_precision = "ieee"`). These are PyTorch 2.14's defaults today, so the CNN runs still repeat; written down so a newer PyTorch or another GPU can't change them silently |
| `models/unet.py` | `UNet(input_channels, base_maps, dropout, levels=3)`: the prototype's SmallUNet. Refuses a tile whose size 2^levels (8) doesn't divide. Added to `ARCHITECTURES`, and a new `TILE_ARCHITECTURES` |
| `data/batching.py` | `TileDataset`, the prototype's Tiling: tiles of tile_size cells every tile_size / 2 cells, on the grid padded so every cell is in some tile's central part. *Training:* the tiles holding any training pixel; labels are the training pixels' own, -1 everywhere else. *Predicting:* the tiles whose central part holds a pixel to predict; a tile answers only for the pixels in its central part (cell_id 0 elsewhere), so every pixel is predicted once, from the tile it sits most centrally in. The padded grid is made once per training and kept on the GPU (2 GB of 8), shared by the training, stopping and prediction tiles, which are cut there, as in the prototype (0.9 s per epoch) |
| `train/loop.py` | `MaskedBCEWithLogitsLoss`: the cross-entropy of the cells labelled 0 or 1, averaged over them; -1 cells count for nothing (PyTorch's multi-class loss has this as `ignore_index`; the binary one lacks it). `train_one_epoch` averages the epoch's loss over the counted cells, and `predict_probabilities` keeps the cells with a cell_id; for the MLPs and the CNN both are every pixel, as now |
| `train/run.py` | `uses_tiles`, and `uses_grid` (CNN or U-Net: both read the predictor grid); `grid_settings` takes base_maps and tile_size (required for a U-Net) in place of hidden_size and patch_size; `new_model` builds a U-Net with the masked loss; `make_loader` builds TileDatasets. `batch_size` counts cells for every model: 65,536 = 16 tiles of 64 × 64 or 64 of 32 × 32, as in the prototype. Tiles are not downsampled (D4). `finished_run` reads tile_size and base_maps back as whole numbers |
| `configs/experiments/unet.yaml` | base_maps [16, 32], tile_size [32, 64], dropout [0.1, 0.3, 0.5], learning rate [1e-3, 5e-4, 1e-4], weight decay [1e-2, 1e-1]; batch_size 65536, max_epochs 1000, patience 30. 72 settings, 864 trainings |
| `report/sections.py`, `verify_ensemble.py` | the report's model description counts weights by whichever settings set the size (base maps for the U-Net); the checker asks `uses_grid` |
| Docs | glossary rows (U-Net, Loss mask, Tile, stitching) point to the package; repo-description (`unet.py`, `unet.yaml`); runbook (the commands); TODO |

**Tests** (a tiny made-up grid, on the CPU):
1. UNet: one logit per cell of the tile, at tiles 32 and 64; 463,713 weights at 90 channels and 16 maps (the prototype's count); a 36-cell tile refused.
2. TileDataset, training: every training pixel is in at least one tile; no validation or test pixel's label is on any tile (theirs are -1); tiles without a training pixel are not cut.
3. TileDataset, predicting: every pixel comes out exactly once. With a stand-in model whose logit is each cell's first channel, every pixel gets its own value back, edge pixels included, so stitching puts each pixel in its place.
4. Masked loss: equals `BCEWithLogitsLoss` on the counted cells alone; changing an ignored cell's logit or label changes neither the loss nor any gradient.
5. The MLPs and the CNN: every existing test passes unchanged.
6. run.py on a tiny U-Net: steps (a) to (d) end to end; nothing downsampled; early stopping sees only half 1; no test label on a training tile; start 1 repeats the grid search; the saved weights and scalers reproduce the test probabilities; `--resume` and `--ensemble-only`.
7. TF32: after `choose_device`, both precisions are as set.

**Real-data check before the long run** (a scratch script on the GPU, repeat 1's folds only, the test set untouched): the package's U-Net at the prototype's base setting, 3 starts. It should land in the prototype's range (3-start average 0.783, mean probability about 0.20) at about 0.9 s per epoch. It also times the setup per training (scaling and padding the grid). If that is a large share of a one-minute training, each fold's grid is kept between settings (4 folds x 2 GB of memory).

**Order:** TF32, UNet, TileDataset, loss and loop, run.py, then the config, report, checker and docs; the real-data check; the user reviews and commits; then the background run. The run: the grid search (about 13 hours: 864 trainings, patience 30 adds about 10 epochs to the prototype's, so about 0.75 minutes each at 16 maps and 1.1 at 32), step (c), step (d) (60 models, about an hour), then `verify_ensemble.py`.

**Not in this step:** flips and rotations (D8), weighting burned pixels (D4's fallback), a deeper U-Net, the report's U-Net results and figure (after the run), future maps (`predict.py`).

## The U-Net in the package: checked on the real data, and three ways to balance it (2026-12-23)

Done as planned (previous entry): `set_float_precision` (called by
`choose_device`), `models/unet.py`, `TileDataset`, `MaskedBCEWithLogitsLoss`,
the U-Net path in `run.py`, `configs/experiments/unet.yaml`, the report's
model description and `verify_ensemble.py`. 249 tests pass (22 new). The
MLP and CNN paths give bit-identical histories and predictions before and
after (one fold of the test data, each). The package's UNet is the
prototype's network (its weights load and give the same logits), and
TileDataset cuts the same tiles as the prototype's Tiling (made-up grid of
230 x 228 cells, tiles 32 and 64). Eight deliberate breaks were each caught
by a test, after one more test was added (losing the skip connections
changes no weight count; a test now checks the kept maps reach the decoder).

**The data file moved.** On 2026-12-23 at 10:18 the colleague renamed
`Datasets/model_ds_2010_2024.csv` into `Datasets/archive/` as
`model_ds_2010_2024_topo_singlepoint.csv` (`cmp`: byte for byte our copy in
`data/`, the file every run read). `data.yaml` names the old path, so a run
now stops at the start ("Can't find the source"). The name suggests a new
table with topography done another way. The check below read the copy.

**Check** (`manual_zone/scratch/check_unet_package.py`, `runs/scratch_unet_package/`):
the prototype's base setting (tile 64, 16 maps, learning rate 1e-3, weight
decay 0.01, dropout 0.1) and its patience (20), repeat 1's four folds, 3
starts (seeds 1984-1986), scored on half 2; the test set untouched.

| Balancing | One start, ROC AUC | 3-start average: ROC AUC | Average precision | Brier skill | Log loss | Mean probability (burned 0.169) |
|---|---|---|---|---|---|---|
| none (run.py's own path) | 0.777 | 0.793 | 0.446 | +0.16 | 0.37 | 0.179 |
| weight (`pos_weight` ~5) | 0.780 | 0.790 | 0.422 | -0.39 | 0.55 | 0.405 |
| mask (1:1, unburned left out of the loss) | 0.780 | 0.792 | 0.453 | -0.36 | 0.55 | 0.417 |
| prototype, none | 0.773 | 0.783 | | | | 0.197 |

- **The package works:** it lands where the prototype did (one start 0.777
  against 0.773, averaged 0.793 against 0.783; the starts differ, the
  shuffling code differs). 0.78 s per epoch and 0.47 minutes per training
  while the machine was free; setting up a training (scaling the grid,
  moving it to the GPU) takes 1-3 s, so no grid needs keeping between
  settings.
- **Balancing changes the ranking by nothing measurable** (ROC AUC within
  0.003 of each other; the per-fold winners differ), and average precision
  by little (mask +0.007, weight -0.024).
- **It does change the probabilities:** balanced, they run at 2.4 times
  the burned share, and the Brier skill score turns negative (worse than
  predicting the burned share everywhere), as for the MLPs and the CNN.
  Unbalanced, the average of 3 starts is at the real level (0.179 against
  0.169). One start alone is not: 0.06 to 0.29, so the ensemble matters
  for the level as well as the ranking.
- So option 1 (no balancing, D4) stands. Repeat 1 only, 4 folds.

**Speed under load:** from the middle of fold 3 on, epochs took 2.0 s
instead of 0.78 s: the user's GAMs (six Rscript processes on the Windows
side, about 100 GB of RAM between them; CPU use 11%) were squeezing the WSL
VM. The grid search's estimate (about 11-13 hours) holds only on a free
machine; with the GAMs running, roughly 2.5 times longer.

**Decided (the user, 2026-12-23):** runs read the copy in `data/` for now
(`data_dir` = `source_dir` = `data`), so the U-Net reads the same table as
every other model. The colleague is aggregating the topographic variables
over the cell, may drop ecoregion, and her PCA of the fire weather may be
followed; a new table would mean rerunning every model. Balancing: none (D4).

## The colleague's new table: topography over the cell (2026-12-23)

She replaced `Datasets/model_ds_2010_2024.csv` at 12:08 with a new version
(2,863,389,582 bytes) and archived the old one as
`Datasets/archive/model_ds_2010_2024_topo_singlepoint.csv` (the table every
run so far read). The U-Net grid search (started on the old table, 329 of
864 trainings done) was stopped, and every model is to be rerun on the new
table (the user).

**What changed** (the two tables compared pixel by pixel on PointID, by a
one-off script):

- **Topography:** each of elevation, slope, tpi, flowacc and tci is now
  three columns, its mean, min and max over the 1.2 km cell
  (`elevation_mean`, ...; lower case), instead of the one value at the cell
  centre (`Elevation`, `Slope`, `tpi`, `flowacc`, `tci`). The old value
  against the new mean: r = 0.996 for elevation, 0.85 slope, 0.37 tci, 0.20
  flowacc, 0.06 tpi: the last three describe a cell quite differently now.
  `Aspect` is unchanged, still the centre's value.
- **Ecoregion (`NA_L3NAME`) is gone.** It was only carried along, never a
  predictor.
- **Everything else is identical:** all 1,311,645 old pixels, in all 123
  shared columns (labels, x/y, fire weather, vegetation, Aspect).
- **5 new pixels**, all unburned, on Alaska's west coast (elevation
  7-99 m), on the grid. Too few to matter, but they shift the random draw
  of unburned training pixels, so the reruns don't reuse the old training
  pixels exactly.

**Decided here** (in `configs/data.yaml` and `data/grid.py`; tests in
`test_grid.py`, `test_explore.py`):

- **All 15 topographic summaries are predictors**, so 99 variables
  (previously 89), 100 channels for the CNN and U-Net. Only elevation's
  three are near-duplicates (r 0.97-0.99); the explorer finds no other pair
  among them at |r| >= 0.95.
- **The same formulas as before**, now named by a suffix (a variable
  `<column>_log10` is log10 of the column, `<column>_asinh` its asinh;
  `TRANSFORMS` and `transformed_from` in `data/grid.py`), so a future table
  needs only `data.yaml`. log10 for all three flowacc columns and asinh for
  all three tpi columns. The middle 98% of pixels then fill 79-80% of the
  scaled range (flowacc mean and max; 10-16% before), 66-67% (tpi min and
  max; about 20% before); `flowacc_min` 19% (it is 1 in 86% of cells: a
  spike, not a tail) and `tpi_mean` 24% (-0.85 to 0.82: asinh is nearly
  linear there). tci and slope stay as they are, as before.
- **Flat cells for the aspect:** previously Aspect 90 and the centre's
  Slope 0 (13,101 cells; another 2,889 at Aspect 90 really face east). The
  centre's slope is gone, and no rule on the new columns matches exactly.
  Now Aspect 90 and `slope_min` 0 (15,584 cells): a flat centre always
  makes the cell's flattest slope 0, so it finds all 13,101, and also takes
  the direction from 2,483 east-facing cells with some flat ground (0.2% of
  pixels). Dropping the rule would instead call all 13,101 flat cells east
  (5 times as many wrong). If she can add the centre's slope back, the old
  rule could return.
- **Where runs read it:** a copy in `data/` (`data_dir: data`), checked
  against hers on the drive on every read (`source_dir` back on the drive).
  Every model of the rerun then reads the same table even if she updates
  hers again, and an update stops the next run instead of mixing tables.
  The old copy is kept as `data/model_ds_2010_2024_topo_singlepoint.csv`.
- **The old runs' folders** (`mlp_*`, `cnn_patch`, `unet`, their logs,
  `explore_data`) go to `runs/old_data_2026-12-10/`, so the reruns can use
  the same names; the scratch folders stay where NOTES points to them.

**Checked:** the copy is byte for byte hers (cmp) and `check-data` passes;
`pixi run explore` finds no missing values, nothing listed that the file
lacks, and as unused only the 35 sums and forest; the table read as a run
reads it (`load_pixel_table`) has 1,311,650 pixels, 99 variables, all
finite, burned share 16.65%. 251 tests pass.

**Not changed:** the reports' quoted numbers (89 variables, 90 channels and
the results), to be updated with the new runs' results; two of the user's
old walkthroughs (`manual_zone/scratch/verify_grid.py`,
`verify_read_pixel_table.py`) read `Slope`, `Elevation` and `NA_L3NAME`,
so they now run only on the old table.

**The test set moved, and is now named (2026-12-23, evening).** The rerun
queue started from c0543e7 and was stopped after 3 trainings: step (a)
printed a test set of 255,962 pixels (15.6% burned), which was the old
repeat 1, fold 1, while the old test set (262,251 pixels in 14 blocks,
17.6% burned) had become fold 1. The 5 new pixels add 5 unburned pixels to
one block, (-14, 20) on the west coast, and no new block. But
`hold_out_test_blocks` (StratifiedGroupKFold) sorts the blocks by their
pixel counts and deals them greedily, so that block moved in the order and
the same five groups of blocks came out in a different order, another one
first. Accepting it would have made the test set the place every
development comparison validated on (the scratch experiments and the U-Net
checks used repeat 1's folds), and turned the old test set into training
data.

So `data.yaml` now names the test set: `test_blocks`, the 14 blocks as
[column, row] on the unshifted 200 km grid, and `make_splits` takes them
when listed (`hold_out_named_blocks` in `data/blocks.py`; dealt as before
when not). Checked on the new table with run.py's own `make_splits`: the
test set is the old one, cell for cell, and every pool pixel keeps its old
fold, half and distance in all three repeats (the 5 new pixels join the
pool: folds 2, 1 and 4 in repeats 1-3). Three new tests in
`test_blocks.py` and one in `test_run.py`. A future table (her PCA, say)
keeps this test set too, as long as it covers those blocks.

## The reruns on the new table: results, and the reports updated (2026-12-25/26)

The queue (FeedforwardTwo, FeedforwardSingle, FeedforwardTapered,
PatchCNN, U-Net; each grid search, final model, ensemble and
`verify_ensemble.py`) ran from 586454d and finished 2026-12-25 08:55. Every
run recorded "uncommitted changes: no" at both record points; every
ensemble passed 30 of 30 checks. Same test set (the 14 named blocks) and
same folds as the old runs, so the two tables compare directly.

| Model | CV, one model | CV, ensemble | Test, final model | Test, ensemble | Test AP, ensemble | Brier skill, ensemble | Mean p, ensemble (17.6% burned) |
|---|---|---|---|---|---|---|---|
| FeedforwardSingle | 0.773 | 0.774 | 0.755 | 0.761 | 0.380 | −0.201 | 0.371 |
| FeedforwardTwo | 0.775 | 0.777 | 0.757 | 0.769 | 0.391 | −0.186 | 0.370 |
| FeedforwardTapered | 0.774 | 0.777 | 0.764 | 0.768 | 0.391 | −0.160 | 0.361 |
| PatchCNN | 0.778 | 0.787 | 0.693 | 0.793 | 0.487 | −0.052 | 0.341 |
| U-Net | 0.775 | 0.783 | 0.718 | 0.770 | 0.432 | +0.144 | 0.159 |

- **The averaged CNN does best,** modestly: on the same folds it beats the
  U-Net on 7 of 12 (+0.004) and FeedforwardTwo on 8 of 12 (+0.010); the
  ensembles' folds range from 0.72 to 0.84.
- **Averaging makes the CNN and U-Net work:** a fold's 5 starts span 0.045
  (CNN) and 0.037 (U-Net) in ROC AUC, against 0.012-0.021 for the MLPs.
- **The CNN peaks at once:** its chosen setting (12: learning rate 1e-4,
  dropout 0.3, weight decay 0.1) has median best epoch 1 (epoch 1 on 7 of
  12 folds), so its final model trained 1 epoch (test 0.693, mean
  probability 0.12). 66% of all its trainings were best by epoch 5.
- **The U-Net** chose setting 27 (64-cell tiles, 16 maps, dropout 0.5,
  learning rate 1e-3, weight decay 0.01). Tile 64 beats 32 by 0.002 and 16
  maps beat 32 by 0.004, averaged over the other settings; learning rate
  1e-4 is clearly worse (0.740 against 0.760-0.762). Median best epoch 18,
  longest training 90 epochs; 12.6 h for 864 trainings.
- **Half 1 flatters the U-Net more:** half 1 minus half 2 averages +0.026
  over its trainings (+0.017 for the chosen setting), against +0.004 to
  +0.005 for the MLPs and the CNN.
- **The new topography changed little:** against the old table's ensembles,
  cross-validation moved by −0.002 to +0.006 and the test set by +0.004
  (FeedforwardTapered) to +0.015 (CNN).

**Reports updated (talking points only; the user writes the prose):**
`training_results.qmd` gets the U-Net in `ALL_RUNS`, a U-Net results
section, CNN and U-Net talking points, the new numbers everywhere (the
user's take-home list, the MLP points, the metric tabs: FeedforwardTwo's
single final model), the U-Net figures (`unets.png`, `tiles.png`) in the
structure tabs, and a rewritten "Which model does best?": the ensemble
table and fold comparison, with the single models and the old-table
random-start experiments in collapsed callouts. `modelling_process.qmd`:
99 variables, 100 channels, 1,311,650 pixels, the halves bias from the
full runs beside the early comparison's, the ensemble as done, and the
U-Net's full run. Report code: `print_ensemble` (single model → ensemble
per cell), `ensemble=True` for `print_fold_comparison`, `metric_table` and
`chosen_fold_scores`, and `print_final_model` no longer says the U-Net was
downsampled. 258 tests pass (3 new); every chunk of the report ran on the
real runs; not test-rendered (that would move the committed HTML).
`manual_zone/scratch/figures_models.py` now draws `unets.png` and
`tiles.png` and the updated `pipeline.png`.

## Calibration: the fixed correction for 1:1 training (2026-12-28)

**The question (the user):** after the reruns, the U-Net's mean
probability matched the burned share and the others' was twice it; is the
U-Net then the clear winner? No: that comes from the training recipe (1:1
downsampling for the MLPs and the CNN, the real share for the U-Net), and a
fixed formula undoes it.

**The correction** ("prior correction"): downsampling keeps every burned
training pixel and a fraction beta = s / (1 - s) of the unburned ones (s:
the training folds' burned share, 0.158-0.169 over the 12 rounds), so a
model's odds come out 1 / beta (about 5) times too high. Multiplying them
by beta, i.e. plogis(qlogis(p) + log(beta)), puts them back; ranks, ROC
AUC and average precision don't change. References (searched and checked
2026-12-28): Prentice & Pyke 1979; King & Zeng 2001; Elkan 2001; Saerens
et al. 2002; Dal Pozzolo et al. 2015; Buda et al. 2018; Phelps & Woolford
2021a, b; Phelps, Lizotte & Woolford (preprint: for random forests the
formula can leave estimates high, so check on held-out data);
van den Goorbergh et al. 2022; Carriero et al. 2025; Phillips & Elith 2013;
Preisler et al. 2004. Full list with links: `modelling_process.qmd`,
"Calibration".

**Checked on the ensembles' validation predictions** (half 2, 12 folds,
`manual_zone/scratch/calibration_check.py`, results in
`runs/scratch_calibration/folds.csv`; the test set not read):

| Model | Mean p: as trained -> corrected (16.6%) | Brier skill: as trained -> corrected | Platt on half 1 |
|---|---|---|---|
| FeedforwardSingle | 0.375 -> 0.148 | −0.287 -> 0.140 | 0.125 |
| FeedforwardTwo | 0.379 -> 0.152 | −0.304 -> 0.139 | 0.129 |
| FeedforwardTapered | 0.372 -> 0.149 | −0.282 -> 0.135 | 0.129 |
| PatchCNN | 0.360 -> 0.158 | −0.265 -> 0.141 | 0.151 |
| U-Net (no correction) | 0.176 | 0.129 | 0.132 |

- Corrected, the CNN's Brier skill beats the U-Net's on 9 of 12 folds
  (+0.012 on average, −0.12 to +0.11): a tie, like the ranking.
- By bin (half 2 pooled): below about 0.4 (about 90% of pixels) within
  0.03 of the observed share; above it every model predicts too high, the
  uncorrected U-Net as well (CNN 0.75 -> 61%, U-Net 0.65 -> 56%):
  overconfidence in unseen blocks, not the correction. The 2026-12-16
  worry (the textbook correction over-corrected the colleague's bins) does
  not hold for ours: the corrected means sit 5-10% under the share, not
  far under.
- Platt scaling (fitted on half 1, scored on half 2) did no better: MLPs
  −0.005 to −0.015, CNN +0.010, each better on about half the folds. Not
  worth a fitted step and its choices.
- Test set (scored once with the correction, the recipe fixed above):
  Brier skill corrected CNN 0.159, U-Net 0.144, MLPs 0.110-0.118; every
  model's mean (0.12-0.16) is under the test blocks' 17.6%: those blocks
  burned more than the pool (16.4%).

**Decided (the user): route 1,** the fixed correction. Code:
`undo_downsampling` in `src/edf_dnn/train/calibration.py` (tests in
`tests/test_calibration.py`, one of them against run.py's own
`downsample` on a made-up population); the report's `calibrated_ensemble`
and `print_calibration` (each cross-validation round with its own training
share; the test ensemble with the mean over the rounds, which moves a
probability of 0.5 by at most 0.006 against either end). `predict.py` will
apply it to the MLP and CNN ensembles. Not taken: route 2 (retrain without
balancing, about 15 GPU hours; the user: worried unbalanced training
would hurt; the U-Net shows it doesn't, for ranking) and route 3 (fitted
calibration, above). 262 tests pass.

**Addendum (2026-12-28, later): thresholds, why balance, and an unbalanced CNN.**

- *Thresholds* (only if a burned/unburned map is wanted; the probability
  map is the main product). On the calibrated CNN ensemble, chosen on half
  1 (all folds pooled) and scored on half 2 (16.7% burned): 0.5 flags 9%
  of pixels and catches 28% of the burned ones (TSS 0.23); flagging as many
  as burned (t = 0.34) flags 16% and catches 45% (0.34); maximum TSS (t =
  0.14, near the burned share, as expected for calibrated probabilities)
  flags 36% and catches 72% (0.44); a cost ratio of 4 (t = 0.2) flags 27%
  and catches 62% (0.42). The U-Net and FeedforwardTwo are within a few
  points. References: Liu et al. 2005 (Ecography 28: 385-393), Freeman &
  Moisen 2008 (Ecological Modelling 217: 48-58), Elkan 2001.
- *Maps (the user: burn-risk maps are wanted):* the calibrated probability
  is the main map; thresholds give optional yes/no versions. Written up in
  `modelling_process.qmd`, "From probabilities to maps", with
  `manual_zone/scratch/thresholds_check.py` (validation pixels only). New
  there: the summed calibrated probabilities give 0.91 (FeedforwardTwo),
  0.96 (CNN) and 1.05 (U-Net) times the number of burned cells on half 2;
  and for future maps, a share-of-cells rule (top 10%) would hide an
  overall rise in risk, so classes and thresholds stay fixed. The user adds
  that the future maps will need novelty maps (the area of applicability,
  parked in 2026-12, now wanted: in time rather than space) and maps of
  where the climate models agree (TODO, under `predict.py`).
- *Why balance at all:* the MLPs and the CNN followed the colleague's 1:1
  design (her XGBoost), and a balanced epoch is 3 times cheaper. The U-Net
  can't drop pixels from a tile, and its weighting and masking options
  didn't change the ranking (NOTES 2026-12-23). So balancing is a workflow
  choice, harmless once corrected, not a need.
- *The correction with repeats, folds and starts:* each model with the
  share of the pixels it trained on (never the share it predicts). A
  round's 5 starts share one value; the 60-model test ensemble is
  corrected with the mean over the rounds in the report, and `predict.py`
  should correct each round's average with its own share, then average.
- *An unbalanced CNN (side check):* `run.py` gets `downsamples(experiment)`:
  `balance: false` under `training` turns downsampling off for an MLP or
  CNN; the U-Net never downsamples and refuses `balance: true`. Config
  `cnn_patch_unbalanced.yaml`: cnn_patch's setting 12 with `balance:
  false`. The report's calibration reads `downsamples`, so that run is
  left uncorrected. 5 new tests (267). Run from a separate checkout (git
  worktree `~/projects/EDF-DNN-side-runs`, links to `data/` and `runs/`;
  runbook, "Running while you edit"), so the user can edit the reports
  while it runs.

## Thresholds and maps in the package (2026-12-28)

The user asked for the threshold and map functions, and how well the models
find the right burned cells.

**Code.** `train/thresholds.py`: `choose_threshold` (0.5, as many as burned,
maximum TSS on steps of 0.005, a cost ratio), `threshold_rules` (chosen on
one set, scored on another), `outcomes`, and `confusion_counts`, moved here
from `report/runs.py` (which still imports it), so one rule decides what
"flagged" means: above the threshold, as in `compute_metrics`.
`report/runs.py`: `out_of_fold_predictions` (every pool pixel's calibrated
ensemble prediction from the round that didn't train on it, once per
repeat; cached while the file is unchanged, since the report asks for it
several times; `calibrated_ensemble` now reads it), `threshold_rules_table`
and `chosen_threshold` (half 1 chooses, half 2 scores, all folds pooled).
`data/grid.py`: `grid_array` (values by `cell_id` onto the grid).
`report/figures.py`: `probability_map` (continuous or classes),
`outcome_map`, `change_map`, with a zoom window in km. Report pieces:
`print_threshold_rules`, `print_probability_maps`, `print_outcome_maps`.
`manual_zone/scratch/thresholds_check.py` now uses the package functions:
the same numbers as before, to 3 decimals. Tests in `tests/test_thresholds.py`
and new tests in `test_grid.py` and `test_report.py`.

**Colours** from the report's palette (the dataviz skill's dark steps),
checked with its validator: the outcome colours (aqua caught, orange
missed, blue false alarm) pass every pair, as a map needs, under
colour-blind simulation and normal vision; four probability classes pass
as an ordered scale. Probability on one blue ramp, dark (low) to light
(high); change blue to red through grey.

**What the maps show** (repeat 1's out-of-fold predictions):
- Seams along 200 km block edges, sharpest for the CNN and the U-Net:
  neighbouring blocks are predicted by different rounds' models, and those
  differ more for the jumpier models. The captions say so; future maps
  average all 60 models and won't have them.
- A ring about 150 km across near x = -1080, y = 2280 km in all three
  models, not in the burns: probably drawn by a driver (TODO).

**How well the models find the right burned cells** (`manual_zone/scratch/
right_cells_check.py`, all 3 repeats, validation pixels only):

| | FeedforwardTwo | PatchCNN | U-Net |
|---|---|---|---|
| Burned cells caught, flagging as many as burned (random: 16%) | 43% | 45% | 44% |
| ... in burned patches of 1-9 cells (2.5% of burned cells) | 19% | 12% | 12% |
| ... 10-99 cells (13%) | 24% | 22% | 19% |
| ... 100-999 cells (34%) | 29% | 32% | 30% |
| ... 1,000+ cells (51%) | 59% | 60% | 61% |
| r, predicted vs burned share, 1.2 km cells | 0.38 | 0.40 | 0.40 |
| ... 12 km squares | 0.49 | 0.51 | 0.50 |
| ... 60 km squares | 0.67 | 0.68 | 0.66 |

The models find the big fire landscapes and miss small fires; the CNN and
U-Net smooth more, so they miss more lone burned cells than the MLP. The
regions are more right than the cells, but even at 60 km the models explain
under half of the variation. The colleague's XGBoost caught 41% at the
matched area on her test set: the same level.


## The CNN's epoch-1 stops, a finer-stopping test, and wider grids (2026-12-28)

**The CNN stops at epoch 1 (the user's question).** `cnn_patch`'s chosen
setting (12: learning rate 1e-4, weight decay 0.1, dropout 0.3) has its best
half-1 ROC AUC at epoch 1 on 7 of 12 folds, and on 22 of its 60 ensemble
starts. Means over the 12 folds: half 1 0.761 at epoch 1, then 0.750, 0.753,
0.729, 0.730 ... 0.723 at epoch 10, while the training loss falls from 0.51
to 0.34; from one epoch to the next half 1 moves by 0.021 on average
(FeedforwardTwo: 0.004, rising to about 0.765 by epoch 9 and level after).
The unbalanced CNN shows the same, so it isn't the balancing. Reading: not a
bug but overfitting from the first epoch, about 1,000 weight updates (about
260,000 balanced pixels in batches of 256; the MLP's epoch is about 63).
Half 1 is checked once per epoch, too coarse to find the best point inside
the first; and the grid chose its gentlest corner (lowest learning rate,
strongest decay), its edge. The training loss always falls: it is measured
on the pixels being fitted; half 1 is what stopping watches.

**Test, queued** (`manual_zone/scratch/cnn_finer_stopping.py`): setting 12
at learning rates 1e-4, 3e-5 and 1e-5, 3 starts on repeat 1's folds; half 1
checked 5 times per epoch, early stopping replayed for "every epoch" (the
runs' rule) and "5 per epoch" (patience 10 epochs either way); each rule's
best weights predict the whole fold, half 2 scores each start and the 3
averaged; yardsticks: the saved `cnn_patch` and `mlp_two_layer` ensembles'
starts 1-3. The mid-epoch checks put torch's random generator back, so
"every epoch" at 1e-4 is the runs' own training: on made-up data it equals
`run.train_model_on_fold` exactly; on the real data it is checked against
`ensemble_history.csv`. It runs from the side checkout (`EDF-DNN-side-runs`,
af28508, the same training code), after `cnn_patch_unbalanced`, so edits to
this tree can't reach it.

**Why not one big CNN grid instead (the user's question).** The grid can't
test checking more often (that is how `fit()` works, not a setting). And one
start per setting can't rank the near-ties: a single CNN start's half-2 ROC
AUC moves by sd 0.019 on a fold (about 0.005 on a 12-fold mean), while the
six 1e-4 settings span 0.770-0.778. The grid's one clear signal is the
learning rate: every 1e-4 setting above every 5e-4 and 1e-3 one. Hidden size
(128) and patch size (9) were fixed from the development-data comparisons
(hidden size and dropout changed little there; patch 15 did no better than
9 at 3 times the cost, maybe from the larger dense layer's room to memorise:
100k, 231k, 428k weights at 9, 15, 21). Weight decay came in on 2026-12-17
because the CNN overfitted within 2-8 epochs; AdamW shrinks each weight by
learning rate x weight decay per update, so at 1e-4 and 0.1 about 1% per
epoch, and less at lower rates: a level of 1.0 belongs in the next grid.

**The U-Net's grid sat at an edge on every axis it searched** (`runs/unet`,
72 settings; best 0.7745): learning rate 1e-3 (top; 1e-4 clearly worst,
0.740 on average against 0.760 and 0.762), 16 base maps (bottom; 16 beat 32,
0.756 against 0.752), tile 64 (top; 0.755 against 0.753); dropout (0.754-0.755)
and weight decay (0.754, 0.755) flat. A single U-Net start moves by sd 0.015
on a fold; the top three settings are within 0.002. Trainings take 0.6-1.0
min. So (the user, 2026-12-28) a wider grid, `configs/experiments/unet_wide.yaml`:
levels [3, 4] (new), base maps [8, 16], tile [64, 128], learning rate
[2e-3, 1e-3, 5e-4], dropout [0.3, 0.5], weight decay [0.01, 0.1]: 96 settings,
1,152 trainings, about 13-15 GPU hours (tile 128 not timed). Weights at 100
channels: 120,449 / 465,153 (8 / 16 maps, 3 levels), 461,633 / 1,827,457 (4
levels). The 8 settings it shares with `unet` are rerun rather than reused
(the same code and GPU, so they should repeat exactly: a check for free).

**`levels` as a grid axis** (`run.py`): `grid_settings` adds it for the
U-Net where the config lists it, and refuses a tile whose side doesn't divide
by 2^levels before any training (the model would refuse it only at the
first batch); `new_model` passes it on (otherwise the U-Net's default, 3, so
`unet.yaml` and its run are unchanged: its grid has no `levels` key and the
same order); `finished_run` reads it back as a whole number
(`WHOLE_NUMBER_SETTINGS`); the report's model-size table names it. Tests:
the grid with and without levels and the refusal; the model built at each
depth; a U-Net run with levels in its grid reading them back whole, its
saved weights fitting the rebuilt model.

**Next, with the CNN test's results:** a focused CNN grid at the learning
rate it points to (patch [9, 15], hidden size [64, 128], weight decay
[0.1, 1.0], dropout [0.3, 0.5]); checking several times per epoch in `fit()`
if it helps; and a second round for both grids' near-ties (several starts
per setting, chosen on their averages): the top few settings, or every new
setting (the user's question). For `unet_wide`: every setting from 5 starts
is 5,760 trainings, about 3 days at 0.7 min; the top 5 need 240 more
(start 1 is the grid's own), about 3 hours.

## Overnight results, the crash, and the report's ranking table (2026-12-29)

**The unbalanced CNN** (`cnn_patch_unbalanced`, setting 12 with
`balance: false`; all four steps, 30 of 30 checks): a tie with the
balanced CNN in cross-validation. Ensemble half-2 ROC AUC higher on 5 of 12
folds, mean +0.001 (fold differences -0.019 to +0.039); average precision
+0.002. As trained, its probabilities are calibrated: Brier skill 0.133 in
cross-validation, against 0.141 for the balanced CNN after the fixed
correction (-0.265 before). Test set (its one scoring): ROC AUC 0.813,
average precision 0.509, Brier skill 0.204, against the balanced ensemble's
0.793, 0.487 and 0.159 corrected. The test set is one place, 14 blocks;
cross-validation, 12 folds, says tie. Its starts stop later (median best
epoch 4 against 2) and vary a little less (sd 0.015 against 0.019 within a
fold). So for the CNN, as for the U-Net (NOTES 2026-12-23), balancing
changes the probability level, not the ranking; the correction makes the
two equivalent.

**The finer-stopping test** (`cnn_finer_stopping.py`, 111 minutes, repeat
1's folds, 3 starts; `runs/scratch_cnn_finer_stopping/`). The built-in check
held exactly: at 1e-4, "every epoch" repeated the ensemble's starts 1-3
epoch by epoch (differences 0.00000) with the same best epochs, on all 12.
Half 2, means over the 4 folds:

| learning rate, stopping | chosen at (epochs, median) | one start | sd between starts | 3 starts averaged | average precision (averaged) | Brier skill (averaged, corrected) |
|---|---|---|---|---|---|---|
| 1e-4, every epoch (the runs) | 1.5 | 0.774 | 0.019 | 0.789 | 0.455 | 0.148 |
| 1e-4, 5 per epoch | 1.7 | 0.778 | 0.022 | 0.795 | 0.454 | 0.171 |
| 3e-5, every epoch | 3.0 | 0.781 | 0.010 | 0.793 | 0.465 | 0.170 |
| 3e-5, 5 per epoch | 3.5 | 0.785 | 0.015 | 0.797 | 0.481 | 0.167 |
| 1e-5, every epoch | 9.0 | 0.792 | 0.009 | 0.805 | 0.489 | 0.174 |
| 1e-5, 5 per epoch | 7.2 | 0.785 | 0.009 | 0.802 | 0.488 | 0.176 |
| FeedforwardTwo (saved ensemble, starts 1-3) | | 0.789 | 0.005 | 0.793 | 0.443 | 0.152 |

- A lower learning rate is the fix: at 1e-5 one start scores as well as
  FeedforwardTwo, starts agree twice as closely, and 3 averaged reach
  0.805 (average precision 0.489). Most of the gain is on fold 1 (3
  averaged: 0.743 at 1e-4, 0.800 at 1e-5); folds 2-4 move by -0.01 to +0.01.
- Checking 5 times per epoch: +0.006, +0.004 and -0.003. Once the
  learning rate is lower the best epoch moves to about 9, where checking
  once per epoch is fine. No change to `fit()` needed.
- 1e-5 is the lowest rate tried, an edge again: the focused CNN grid
  should include 3e-6. Trainings at 1e-5 ran 11-40 epochs, 2.4-8.4 min with
  the 5 checks.
- Four folds and three starts: a direction, not a verdict; the grid on all
  12 folds decides.

**The crash** (2026-12-29, about 06:20; the GAMs were running too): the
unbalanced CNN and the finer-stopping test had finished on 12-28 (16:56
and 18:56). `unet_wide` stopped at 655 of 1,152 trainings (repeat 2,
setting 68 of 96); its files are saved after every training, so `--resume`
from `EDF-DNN-side-runs-2` carries on. Z: has to be mounted first (the
data copy is checked against it). The first side checkout
(`EDF-DNN-side-runs`) is removed; its results are in `runs/`.

**The report's ranking table** (the user, 2026-12-29): the same score
columns for every model (best epoch, half-2 ROC AUC mean ± SD, half-2
average precision); "ROC AUC, half 1" dropped (a check on the halves, not a
result); "folds done" only while a run is going; hyperparameters a grid
holds at one value named once above the table, read from the config
(`searched_and_fixed` in `report/runs.py`). The single final model (step c)
leaves the report: each model's best result is its ensemble (the
calibration plan, next).

**Addendum (2026-12-29, afternoon): the crash's record, balancing, learning rates.**

- *The crash.* Windows' System log: an unexpected stop at about 05:45
  (Kernel-Power 41: no bug-check code, no power-button press), restarted
  08:34. No low-memory warning (Resource-Exhaustion-Detector 2004), no
  hardware (WHEA) or GPU-driver errors before it. `unet_wide` trained at its
  usual 0.7-1.1 min per training up to its last line. So no recorded cause.
  The user: the GAMs have peaked at 224 GB (then about 136 GB); Windows has
  256 GB and WSL may take 125 GB (no `.wslconfig`). Memory is the likely
  suspect, not proven. Now: `manual_zone/scratch/memory_log.sh` logs both
  sides once a minute (`runs/scratch_memory_log.csv`, from 16:44; at the
  start: Windows 138 GB free, R 92 GB, WSL 3 GB); the MLP check runs under
  `/usr/bin/time -v` for its peak; then a cap (runbook, "Sharing Cuddles with
  the GAMs").
- *Balancing.* The MLP has never trained unbalanced: geocomp-2025 compared
  only `pos_weight` with downsampling (0.798 against 0.796) and kept
  downsampling for its 3.7x faster epochs. With the U-Net (three ways within
  0.003) and the CNN (a tie) unaffected, `mlp_two_layer_unbalanced.yaml`
  checks the MLP. The user: if it ties, every model runs unbalanced (one
  recipe; honest probabilities, no correction; all unburned pixels used), a
  step away from the colleague's 1:1 training that the `balance` switch keeps
  reversible.
- *The CNN's learning rate.* The user: search the learning rate alone, the
  rest fixed at setting 12. Weight decay goes with it: AdamW's pull per
  update is learning rate x weight decay, about 1% per epoch at 1e-4 and 0.1
  (about 1,000 updates), 0.1% at 1e-5 and 0.01% at 1e-6. So
  `cnn_patch_low_rate.yaml` is learning rate [1e-5, 3e-6, 1e-6] x weight
  decay [0.1, 1.0]; its `balance` waits on the MLP check.
- *Does the U-Net want lower rates too? No: the opposite.* Half-2 means by
  learning rate: `unet` 0.740 / 0.760 / 0.762 at 1e-4 / 5e-4 / 1e-3 (median
  best epochs 8, 14, 18); `unet_wide` so far 0.768 / 0.772 / 0.774 at 5e-4 /
  1e-3 / 2e-3 (repeat 1, complete: 0.768 / 0.775 / 0.777). The U-Net's batch
  is 65,536 cells (16 tiles) against the CNN's 256 pixels, so it makes about
  27 updates per epoch (about 430 tiles) against about 1,000. Each update
  averages over far more cells, so its steps are smoother and can be bigger;
  the CNN's many small noisy steps overfit within an epoch at 1e-4. The
  CNN's lesson that does carry over: search past the grid's edge, which for
  the U-Net is the top (`unet_wide` already goes to 2e-3; the gain is
  flattening).

## Balanced against unbalanced FeedforwardTwo; peak memory (2026-12-30)

`mlp_two_layer_unbalanced` (setting 2, `balance: false`; 473c2ed, clean)
finished 2026-12-29 in 76 min; `verify_ensemble.py` 30 of 30. Ensembles,
half 2 (balanced: probabilities with the fixed correction):

| | balanced | unbalanced |
|---|---|---|
| CV ROC AUC (mean of 12 folds) | 0.777 | 0.773 |
| CV average precision | 0.412 | 0.408 |
| CV Brier skill | 0.139 (corrected) | 0.135 (as trained) |
| CV mean probability (16.6% burned) | 0.152 (corrected) | 0.154 |
| one start, CV ROC AUC | 0.771 | 0.767 |
| test ROC AUC / average precision | 0.769 / 0.391 | 0.767 / 0.388 |
| test Brier skill / mean probability (17.6% burned) | 0.118 / 0.134 | 0.120 / 0.139 |
| best epoch (median) / ensemble minutes | 22 / 35 | 6 / 61 |

- Fold by fold the unbalanced ensemble is higher on 3 of 12 folds (ROC AUC),
  mean -0.004; the differences run -0.030 to +0.022 (sd 0.013, so the mean's
  standard error is about 0.004). Average precision -0.004 (4 of 12), Brier
  skill -0.004 (5 of 12). A tie, at most a hair in favour of balancing; the
  CNN's check went the other way (+0.001, 5 of 12).
- Unbalanced, the probabilities land where the corrected balanced ones do,
  with no correction step. Epochs have 3 times the pixels, so best epochs
  are about a third (22 -> 6) and the ensemble took 1.7 times as long.
- Peak memory (`/usr/bin/time -v`, "Maximum resident set size"): 7.9 GB for
  the MLP run. The CNN run's high-water mark after its grid and 50 ensemble
  starts: 12.5 GB.
- The memory log overnight (2026-12-29 16:44 to 12-30 08:17): R processes
  111-114 GB (no peak near 224 GB), Windows never below 103 GB free, WSL's
  virtual machine at most 22 GB (about 15 GB in use plus 7 GB file cache).
- *First read of `cnn_patch_low_rate`* (unbalanced, grid done, ensemble
  running): single starts over all 12 folds, 0.772-0.778 for the six
  settings, against 0.769 for the unbalanced CNN at 1e-4 and 0.778 for
  cnn_patch's chosen 1e-4 (the best of 18, so flattered). Chosen: 3e-6 with
  weight decay 1.0 (0.778); weight decay made no difference. The lower rates
  help on repeat 1 (0.785-0.796 against 0.779) but not on repeat 3, so the
  finer-stopping test's +0.018 on repeat 1 was partly that repeat's luck. The
  ensemble decides.

**Decision (the user, 2026-12-30): no balancing, for every model.** The
MLP's check and the CNN's tied with their balanced runs, and the U-Net was
never balanced. Unbalanced training keeps the probabilities at the real
burned share (no correction step), uses every unburned pixel, and gives the
three families one recipe. It departs from the colleague's 1:1 training; the
`balance` switch keeps it reversible.

- `mlp_single`, `mlp_two_layer` and `mlp_tapered` now say `balance: false`
  and rerun under the same names, so the report keeps reading them.
  *Changed the same evening (the user): nothing is "old".* The balanced runs
  stay live beside the unbalanced ones, in case we revert: renamed to
  `runs/<name>_balanced/` (logs too), each with its own config
  `configs/experiments/<name>_balanced.yaml` (the balanced config of
  0fa7a00, renamed, with `balance: true`; grids checked equal to the saved
  runs'). The report decides whether to correct from
  `configs/experiments/<name>.yaml`, not from the run's saved config, so the
  balanced runs need these configs; with them the report corrects them
  (checked: 0.37-0.38 to 0.15). The default in `run.downsamples` stays
  `true`: the old saved configs have no `balance` key.
- The CNN's main run becomes `cnn_patch_low_rate` (unbalanced; its ensemble
  is finishing); `cnn_patch` and `cnn_patch_unbalanced` stay as records.
- Calibration (the fixed correction) leaves the report's main tables; its
  code stays for balanced runs (docs/report-plan.md).
- Order on the GPU: `cnn_patch_low_rate` finishes; the user caps WSL
  (`.wslconfig`, 32 GB; runbook, "Sharing Cuddles with the GAMs"); `unet_wide`
  resumes; then the three MLP grids, each followed by `verify_ensemble.py`.
  Unbalanced MLP trainings took about 1.6 times the balanced ones in the
  check, so the three grids with their ensembles take roughly 15-20 hours.

## Balanced against unbalanced, pixel by pixel (2026-12-30)

The colleague asked whether dropping balancing changes individual pixels or
the map's patterns, not only the domain-level scores, and whether unbalanced
networks' probabilities settle at the burned share as a random forest's or
XGBoost's do. `manual_zone/scratch/balance_pixel_check.py` compares the two
pairs that differ only in balancing (FeedforwardTwo: `mlp_two_layer` against
`mlp_two_layer_unbalanced`; PatchCNN: `cnn_patch` against
`cnn_patch_unbalanced`) on every pool pixel (1,049,399), each predicted by the
15 models that never trained on it (out-of-fold, 3 repeats x 5 starts; balanced
runs corrected per round). The test set is not read. Results and figures in
`runs/scratch_balance_pixels/`.

| | FeedforwardTwo | PatchCNN |
|---|---|---|
| Mean probability: balanced as trained / corrected / unbalanced (16.4% burned) | 0.382 / 0.153 / 0.154 | 0.366 / 0.160 / 0.171 |
| Rank correlation, pixel by pixel | 0.979 | 0.958 |
| Median difference of a pixel | 0.012 | 0.021 |
| Flagged by both (as many as burned) | 91% | 84% |
| Typical difference (RMS) | 0.031 | 0.061 |
| ... expected from the starts' luck alone | 0.017 | 0.056 |
| ... balancing's own part | 0.025 | 0.018-0.025 |

- **Yes, they settle at the burned share,** as the colleague's trees do:
  unbalanced 0.154 and 0.171 against 16.4% burned. Balanced networks sit at
  0.37-0.38 until corrected. The spread (10th-99th percentiles) and the
  reliability diagrams match too.
- **Pixels move a little, for real.** Balancing's own part is about 0.025 per
  pixel (root mean square) in both models, found by taking out what two
  ensembles of the same recipe differ by (starts 1-2 against 3-4). For the MLP
  that is more than a 15-model ensemble's luck (0.017); for the CNN much less
  (0.056): its start lottery dominates.
- **Where:** the MLP's unbalanced probabilities are slightly flatter (+0.005
  where low, -0.01 where high); the CNN's slightly higher in the middle
  (+0.02-0.03 at 0.15-0.45). On the maps the differences are regional patches
  of up to about 0.05 (MLP), not a domain-wide shift.
- **The CNN's maps depend on its starts:** two 6-model ensembles of the same
  recipe differ by regional patches of 0.1. A 60-model average halves the
  15-model luck (about 0.028 RMS), so the future maps need the full ensemble.
- **Neither catches more burned pixels.** Per round (5 starts), flagging as
  many pixels as burned catches 43.2% of the burned ones either way for the
  MLP (45.1% and 45.2% for the CNN); unbalanced is ahead in 7 of 12 rounds,
  by -0.03 to +0.03 (CNN -0.06 to +0.03). The top 5% and top 30% tie too (5-6
  of 12). At the top 5% the two recipes pick somewhat different pixels (their
  gap is about twice two sets of starts'), but not better ones.
- Neither recipe is more right: they tie on half-2 scores, on reliability and
  on burned pixels caught. The user, 2026-12-30: convinced; the decision to
  drop balancing stands.
- The difference maps (6 models against 6) look stronger for the CNN than its
  histogram suggests: the colour stops at +/-0.1, and about a fifth of its
  pixels move more than that, by luck as much as by recipe.

## The CNN's lower learning rates: better single networks, not a better ensemble (2026-12-30)

`cnn_patch_low_rate` (unbalanced; patch 9, hidden size 128, dropout 0.3;
learning rate 1e-5 / 3e-6 / 1e-6 x weight decay 0.1 / 1.0) finished with 30 of
30 checks, peak memory 12.5 GB.

- **Grid (one start per fold, 12 folds):** 1e-5 0.775, 3e-6 0.777, 1e-6 0.773
  (weight decay made no difference). For a single network the curve peaks at
  3e-6, so the edge is found, but the top is flat: 1e-5 to 1e-6 lie within
  about 0.005, the luck of a 12-fold mean of single starts. Median best epoch
  4 / 7 / 15.5, about 4.5 / 5.5 / 8.7 minutes a training.
- **Single networks got better and steadier:** one start 0.772 against 0.765
  at 1e-4 (`cnn_patch_unbalanced`), and starts on the same fold differ by sd
  0.009 against 0.015. The lottery mostly goes away.
- **The ensemble got slightly worse:** 5 starts averaged, 0.782 against
  0.789 at 1e-4, both unbalanced; -0.006 on average, ahead on 6 of 12 folds
  (-0.09 to +0.04). Averaging gains only +0.010 at 3e-6 against +0.024 at
  1e-4: the starts agree, so there is less to cancel. The test scores point
  the same way; not used to choose.
- **So the grid's ranking (one start) and what we use (the 5-start average)
  disagree for the CNN.** The best CNN we have is still 1e-4 unbalanced
  (`cnn_patch_unbalanced`, 0.789). Choosing CNN settings needs their
  ensemble scores: the "second round" (TODO). Which CNN run the report shows
  is open (docs/report-plan.md).

**`unet_wide`, partway (repeat 1 complete, 384 of 1,152 trainings):**
learning rate 5e-4 0.768, 1e-3 0.775, 2e-3 0.777, still rising slightly at
the top (tile 128: 0.772 / 0.775 / 0.779; tile 64 flat from 1e-3). Levels,
base maps, dropout and weight decay flat (0.773-0.774 each); tile 128 a
little ahead (0.775 against 0.771). A higher-rate step (4e-3) waits for the
full 12 folds, as planned.

**Queue changed (the user, 2026-12-30):** the MLP reruns are lower priority
than tuning the CNN and the U-Net, so only `unet_wide` and its checker are
queued (the chain's waiting shell was stopped; the training was not touched).
The balanced MLP runs stay live as `<name>_balanced` (see the decision above).
