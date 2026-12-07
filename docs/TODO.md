# TODO.md

Open items by phase. The full reasoning is in [plan.md](plan.md).
Each step: Claude explains and drafts, the user writes or approves, then
review. Every new function comes with its tests. See [NOTES.md](NOTES.md) for context.

## Phase 0-1: repo and environment

- [x] Folder skeleton, configs drafts, development data
- [x] pixi environment (CPU + declared cuda), editable package install, smoke test
- [x] Set git name/email in WSL, review the skeleton, first commit
- [x] Create the EDF-DNN GitHub repo and push
- [x] Delete geocomp-2025's local pixi env (3.1 GB) and its old Jupyter kernel
- [x] Copy development data into `data/` (replacing links to geocomp-2025)
- [x] Docs moved to `docs/` (+ repo description, glossary); `jobs/` renamed `cluster_jobs/`
- [ ] Archive geocomp-2025 on GitHub and delete its local folder (nothing in EDF-DNN depends on it)

## Phases 2-3, part 1: MLPs running again

Rebuild the old geocomp-2025 pipeline in the new structure, with random
stratified folds as before, so the old AUCs are a fair check (see NOTES.md,
2026-11-17).

- [x] `data/grid.py`: `open_stack` opens a raster and selects bands by name
- [x] `data/grid.py`: `crop_to_grid`, crop historical to the future grid
- [x] `data/grid.py`: `to_pixel_table`, stack -> pixel table with `cell_id` and x/y (replaces the old `load_historical`)
- [x] `train/metrics.py`: `compute_metrics` (average precision instead of trapezoid PR-AUC)
- [x] `data/normalise.py`: sklearn `MinMaxScaler`, with `save_scaler`/`load_scaler` (pickle in the run folder)
- [x] `data/batching.py`: `table_to_tensors` (a `TensorDataset`) + `batch_loader`, instead of a `PixelDataset` class
- [x] `train/loop.py`: `choose_device`, `train_one_epoch`, `predict_probabilities`, `fit` (early stopping on validation ROC AUC, patience 30, max 1000 epochs)
- [x] `data/splits.py`: `hold_out_test`, `assign_folds` (stratified), `downsample`
- [x] `train/run.py` (a): configs, run folder (`overwrite`, `config.yaml`, `git_commit.txt`), pixel table, test set and folds (`splits.csv`)
- [x] Rename the loaded historical pixel table `table` -> `historical_data` (run.py `main`, test_run, scratch scripts; verify_normalise.py by hand). Function arguments named `table` stay: they take any pixel table
- [x] `train/run.py` (b): one fold (scaler on the full training fold, then downsample), then the grid search; save per-pixel predictions (`cell_id`, label, probability) so curves and new metrics need no retraining
- [x] `train/run.py` (c): final retrain on the whole pool for the median best epoch (log the mean too, to compare), scored once on the test set; `--final-only` for a folder whose cross-validation finished earlier
- [x] MLP variant configs: `mlp_single`, `mlp_two_layer`, `mlp_tapered` (full grids), plus `dev_quick` for building code only
- [ ] Run the three MLP grids (learning rate 1e-4 dropped on the development data: 8 settings each); compare single and two-layer with the old AUCs
  - [x] `mlp_two_layer` (finished 2026-12-01, step (c) via `--final-only`): cross-validation ROC AUC 0.918, test 0.928; `verify_run.py` all True
  - [ ] `mlp_single`, `mlp_tapered`
  - [ ] Check `epochs_run` and `best_epoch` in each `cv_folds.csv`: did any fold reach the 1000-epoch cap?
- [ ] `verify_run.py`: a section for the step (c) files (test pixels = splits.csv's test set, test metrics recomputed, `model.pt` + `scaler.pkl` reproduce the test predictions)

## After the MLPs run: imbalance as an ensemble

- [ ] Repeated downsampling ("EasyEnsemble"): at least ~13 runs, each with all burned + a fresh random set of unburned pixels, predictions averaged (advice from Saverio, see NOTES 2026-11-19)
- [ ] Compare: one model with fresh unburned pixels every epoch; many small runs (e.g. 100 x 1,000 + 1,000)
- [ ] Correct averaged probabilities for the sampling ratio before mapping absolute burn probability

## Phases 2-3, part 2: spatial folds and prediction

- [ ] Spatial folds, for every model (design and reasoning: NOTES 2026-12-02). Parked 2026-12-02 until the master-grid data arrive; **`run.py` (a) un-parked 2026-12-04**: random folds mislead model selection for both networks (NOTES 2026-12-04, blocked fold). Block size, d and repeats still wait for the real data
  - [x] `verify_blocks.py` (scratch): blocks of 25, 50 and 100 km, test blocks and folds, with maps; burned share and pixel count per fold; share of validation pixels kept at d = 2, 5 and 10 km (50 km to start; results in NOTES)
  - [x] `data/blocks.py` + tests: block id from x/y (with `offset_km` for shifted grids); test blocks and folds (`StratifiedGroupKFold`); distance to the nearest training pixel (`KDTree`)
  - [ ] On the real data: rerun `verify_blocks.py`; confirm the block size (50 km on the development data)
  - [ ] `run.py` (a): blocks or random folds chosen in `data.yaml` (random runs stay reproducible); `block_id` in `splits.csv`; distance to training saved with the validation and test predictions
  - [ ] `run.py` (b): repeated spatial cross-validation: `n_repeats` in `data.yaml`; repeat r shifts the block grid by r x block size / n_repeats and draws folds with seed + r; the test set stays fixed (unshifted grid); a `repeat` column in the cv files; setting chosen on the mean over repeats x folds, final epochs = their median
  - [ ] One blocked `mlp_two_layer` grid: validation AUC by distance bin, settings' ranking and best epochs at a few d, from the saved predictions -> choose d (possibly 0)
  - [ ] If d > 0: early stopping, grid search and test score use only pixels >= d; rerun the MLP grids
  - [ ] CNN: the same map and d, checked with the CNN's own distance curve; U-Net tiles inside blocks
  - [ ] Optional: block-bootstrap confidence interval on the test AUC from the saved predictions
- [ ] Rebuild a float32 future stack from the future CSV via `ID`
- [ ] `predict.py`: trained run -> future burn-probability GeoTIFF
- [ ] Future pixels have no labels: `table_to_tensors` and the prediction function need a no-label path

## Phase 4: patch CNN, then U-Net

Plan in NOTES 2026-12-02 ("Patch CNN: plan"). Built on the development data and random folds: scores are "does it learn" checks only, not comparable with the MLP until spatial folds are in.

- [x] `reprex_patches.py` (scratch): cut a patch by hand on a made-up 5 x 6 grid (cell_id -> row and column, padding the grid, missing cells as 0 plus a valid channel)
- [x] `PatchDataset` in `data/batching.py` + tests: `table_to_grid` puts the scaled predictors back on the grid by `cell_id`, plus a valid channel; `PatchDataset` pads it and cuts a window per pixel on the fly (`unfold`), yielding `(patch, label, cell_id)` so the training loop works unchanged
- [x] `verify_batching.py` on the real data: grid round trip, three patches plotted next to the map, every validation patch centre = the MLP's features, one epoch of batches timed without a model (results in NOTES)
- [x] `PatchCNN` in `models/cnn.py` + tests (kernel, stride, padding, pooling, channels discussed first); registered in `ARCHITECTURES`
  - [x] `reprex_cnn_layers.py` (scratch): a convolution checked by hand, padding and stride, pooling on feature maps, where the centre goes when an odd patch is pooled, four ways to end the convolutions
  - [x] Design decisions: the recommended settings (NOTES 2026-12-03)
  - [x] `reprex_cnn_learning.py` (scratch): how kernels learn, on a made-up landscape (asked for 2026-12-04)
  - [x] `models/cnn.py` + tests; `run.py`'s `new_model` still builds MLPs only (it needs `patch_size` and the valid channel: last step)
- [x] One-fold walkthrough, a few epochs, timed: is a CNN grid feasible on the laptop's CPU? (results in NOTES 2026-12-04)
  - [x] `walkthrough_cnn.py` (scratch): fold 1, 5 epochs at batch 256: 48 s per epoch, validation ROC AUC 0.904
  - [x] `compare_cnn_batch_size.py` (scratch): 256 vs 4096, 30 epochs each: 256 is faster and learns far more per epoch (recommended). Its ROC AUC of 0.979 shows the random-fold leak (neighbouring windows, same labels), so epochs, patience and the grid can't be set on random folds
- [x] `compare_mlp_cnn_blocked.py` (scratch, agreed 2026-12-04): one blocked fold (`blocks.py`, 50 km placeholder), MLP and CNN side by side. Blocked ROC AUC: logistic 0.712, MLP 0.765, CNN 0.767 (best at epoch 1, then overfits); random folds had 0.712 / 0.913 / 0.979 (NOTES 2026-12-04)
- [x] `compare_models_blocked_cv.py` (scratch, overnight 2026-12-04): all five blocked folds, logistic, MLP and four CNN variants (patch 15 or 9, learning rate 1e-3 or 1e-4); distance curve over all folds and scores at d = 0-10 km: spatial plan step 3 on the development data. Mean ROC AUC: logistic 0.704, MLP 0.760, CNNs 0.756-0.768 (no CNN clearly above the MLP); patch 9 as good as 15 at a third of the time; 1e-4 doesn't help; the curve doesn't level off by 10 km (NOTES 2026-12-04, five blocked folds)
- [x] Weekend additions to `compare_models_blocked_cv.py` (2026-12-05, 5.5 hours, log in `runs/scratch_blocked_cv/run_weekend.log`): the MLP and patch-9 CNN from two more training seeds (how much a score moves by chance), patch 3, patch 9 with hidden 64 or 128 and dropout 0.1, 0.3 or 0.5, and the rest of the `mlp_two_layer` grid on blocked folds. Seed noise small (0.001-0.002 on the five-fold mean); CNN patch 9 leads the MLP by ~0.01 with every seed, but only ~0.003 at d >= 5 km, and early stopping flatters the CNN by about as much; patch 3 = MLP; head and dropout change little; the MLP grid is flat, 1e-3 ahead of 5e-4 (NOTES 2026-12-05)
- [ ] Review before step 6 (user; scripts and results of 2026-12-03 to 05), in this order:
  - [ ] `reprex_cnn_layers.py`: the building blocks (a convolution checked by hand, padding and stride, pooling)
  - [ ] `models/cnn.py`: `PatchCNN` against NOTES "Patch CNN: design (2026-12-03)". Check by hand: 231,265 weights at patch 15, hidden 128 (conv 26 -> 32 and 32 -> 64 with 3 x 3 kernels, two batch norms, 64 x 5 x 5 -> 128 -> 1)
  - [ ] `tests/test_models.py`, the "Patch CNN" section from line 48; `pixi run test` passes
  - [ ] `walkthrough_cnn.py`: side by side with `walkthrough_mlp.py`, only sections 4 (patches) and 5 (the model) differ. Check: a batch is (256, 26, 15, 15) = pixels, 25 predictors + the valid channel, rows, columns; about 48 s per epoch; ROC AUC 0.904 after 5 epochs
  - [ ] `compare_cnn_batch_size.py`: weight updates per epoch = training pixels / batch size, rounded up (434 vs 28); the table in NOTES 2026-12-04 "first runs"
  - [ ] `check_neighbour_labels.py` (new 2026-12-05): reproduces the leak numbers in the same NOTES entry (99.8%, 5.1 of 8 neighbours, 97%; 87% and 82% in 15 x 15; 210 of 225)
  - [ ] `compare_mlp_cnn_blocked.py`: one blocked fold; the drops 0.913 -> 0.765 (MLP) and 0.979 -> 0.767 (CNN) and the distance table (NOTES "One blocked fold")
  - [ ] `compare_models_blocked_cv.py`: the skip logic (`done`) and the per-model settings (`settings.get`); run section 3 on its own and compare with NOTES "Five blocked folds" and the weekend entry
  - [ ] The NOTES entries of 2026-12-04 and 05, TODO phase 4, runbook item 6
- [ ] `run.py` + `configs/experiments/cnn_patch.yaml`: the patch path in `prepare_loaders`, `patch_size` passed to the model and searched in the grid

## Phase 5: cluster (PBS scripts in `cluster_jobs/`, Casper GPU test, grid search as job array)

## Phase 6: Quarto reports from `runs/`

- [ ] If a burned/unburned map is ever needed: TSS-vs-threshold curve from saved validation predictions (see NOTES 2026-11-19)

## Waiting on colleagues (new master-grid data)

- [ ] One `cell_id` + x/y carried in every product
- [ ] float32 rasters with band names and defined nodata
- [ ] Decadal summaries: which periods, and a burn label per period?
- [ ] Meaning of ysb = 100, and the reference date for years-since-burn
- [ ] Burned fraction per pixel: threshold it to `burned01` (threshold in `data.yaml`, sensitivity check) or model the fraction directly? And which threshold, and which fire years (about 40 years of perimeters, overlaid), made the current `burned01`? (see NOTES 2026-11-24)
- [ ] Final variable set common to historical and future (and which skewed ones, like `flowacc_1km`, need a log before scaling: see NOTES 2026-11-18)

## Benched

- GRU / CNN-GRU (no annual time series)
