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
- [ ] Run the three MLP grids (learning rate 1e-4 dropped on the development data, back since 2026-12-17: 18 settings each); compare single and two-layer with the old AUCs. **Now on the real data with 200 km blocked folds, after `run.py` (a)** ("new runs of everything", the user 2026-12-11); the development-data results below are history (NOTES)
  - [x] `mlp_two_layer` (finished 2026-12-01, step (c) via `--final-only`): cross-validation ROC AUC 0.918, test 0.928; `verify_run.py` all True
  - [ ] `mlp_single`, `mlp_tapered`
  - [x] Check `epochs_run` and `best_epoch` in each `cv_folds.csv`: did any fold reach the 1000-epoch cap? `mlp_two_layer`: yes, 33 of 40 folds (all at 5e-4, 13 of 20 at 1e-3), so the random-fold grid compared settings at a fixed budget; on blocked folds no MLP came near it (NOTES 2026-12-07). Check again in every new run, above all at learning rate 1e-4 (back in every grid, 2026-12-17; the CNN's cap is 1000 too)
- [x] `verify_run.py`: a section for the step (c) files (test pixels = splits.csv's test set, test metrics recomputed, `model.pt` + `scaler.pkl` reproduce the test predictions). Done 2026-12-17, with the blocked split: sections for blocks and repeats, distances (a slow recount), and step (c); passes on `runs/dev_quick`

## After the MLPs run: imbalance as an ensemble

- [ ] Repeated downsampling ("EasyEnsemble"): at least ~13 runs, each with all burned + a fresh random set of unburned pixels, predictions averaged (advice from Saverio, see NOTES 2026-11-19)
- [ ] Compare: one model with fresh unburned pixels every epoch; many small runs (e.g. 100 x 1,000 + 1,000)
- [ ] Correct averaged probabilities for the sampling ratio before mapping absolute burn probability

## Phases 2-3, part 2: spatial folds and prediction

- [ ] Spatial folds, for every model (design and reasoning: NOTES 2026-12-02). Parked 2026-12-02 until the master-grid data arrive; **`run.py` (a) un-parked 2026-12-04**: random folds mislead model selection for both networks (NOTES 2026-12-04, blocked fold). Block size, d and repeats: now on the real data (arrived 2026-12-08). **Block size decided (the user, 2026-12-16): 200 km**, the colleague's, so our folds are comparable with her models (`block_size_km` in `data.yaml`; NOTES 2026-12-16)
  - [x] `verify_blocks.py` (scratch): blocks of 25, 50 and 100 km, test blocks and folds, with maps; burned share and pixel count per fold; share of validation pixels kept at d = 2, 5 and 10 km (50 km to start; results in NOTES)
  - [x] `data/blocks.py` + tests: block id from x/y (with `offset_km` for shifted grids); test blocks and folds (`StratifiedGroupKFold`); distance to the nearest training pixel (`KDTree`)
  - [x] On the real data: rerun `verify_blocks.py`, with 200 km among its sizes (its loading already switched to the real data in step D). It holds the prototype's own copies of the functions: switch it to import from `edf_dnn.data.blocks` first, so the package is what gets checked. Done 2026-12-16: imports `edf_dnn.data.blocks`, sizes 50/100/200 km, section 7 compares `test_fraction` 0.1 and 0.2 over shifted grids (NOTES 2026-12-16)
  - [x] Decide `test_fraction` (0.1 or 0.2, the colleague's) and `n_folds` (5, or 4 as hers) at 200 km, before any overnight run (the user, 2026-12-16). Decided 2026-12-16: 0.2 and 4 folds, the colleague's split (`data.yaml`; NOTES 2026-12-16)
  - [x] Since the split changed (0.1 / 5 folds -> 0.2 / 4, 2026-12-16) and then the variables (90 -> 89: flowacc and tpi transformed, forest dropped; CNN channels 91 -> 90): comments in the scratch scripts that give numbers from before (pixel and batch counts, variable and channel counts, weight counts, ROC AUCs, timings in the walkthroughs and `verify_*` scripts) are out of date until each script is next run. Rerun after the split change, but before the variable change: `runs/dev_quick` (and `verify_run.py` on it), `figures_folds.py`, `figures_models.py` (rerun `figures_models.py` once the overnight run has finished: 90 channels). `cnn.py`, `test_models.py` and the glossary already give 90. Done 2026-12-17 for the ones `run.py` depends on: `runs/dev_quick` rerun on blocks and repeats, `verify_run.py` on it, `walkthrough_mlp.py` (now blocks and halves: matches `dev_quick`'s repeat 1, fold 1 exactly), `figures_models.py` (90 channels; `pipeline.png` with blocks, halves and repeats). The other scratch scripts keep their old numbers until next run (their own headers say so where it matters)
  - [x] `run.py` (a): ~~blocks or random folds chosen in `data.yaml`~~ blocks only: random folds removed from `run.py` (the user, 2026-12-17: "transfer entirely to blocked"); `block_id` in `splits.csv`; validation halves (early stopping on half 1, scores on half 2, `stopping_half_roc_auc` beside them); distance to training in `folds.parquet` (validation) and `test_predictions.parquet` (test). Done 2026-12-17: `make_splits`, `deal_folds`, `fold_split` in `run.py`; tests 159 -> 168, each new behaviour checked by breaking it on purpose; `dev_quick` on the real data (NOTES 2026-12-17)
  - [x] `run.py` (b): repeated spatial cross-validation: `n_repeats` in `data.yaml` (3, the user 2026-12-17); repeat r shifts the block grid by (r - 1) x block size / n_repeats (the seed alone changes nothing: `StratifiedGroupKFold` only uses it to break ties, NOTES 2026-12-16); the test set stays fixed (unshifted grid); a `repeat` column in the cv files; setting chosen on the mean over repeats x folds, final epochs = their median. Done 2026-12-17; repeat 1 runs first for every setting, so the plain blocked result is complete early (NOTES 2026-12-17)
  - [ ] Weighted scoring, as an alternative or companion to the cutoff d: each validation and test pixel weighted in the score by its distance to training (`sample_weight` in `roc_auc_score`, from the saved predictions, no retraining). Consider together with repeated spatial cross-validation when spatial folds return (user, 2026-12-07; NOTES 2026-12-07)
  - [ ] One blocked `mlp_two_layer` grid: validation AUC by distance bin, settings' ranking and best epochs at a few d, from the saved predictions -> choose d (possibly 0)
  - [ ] If d > 0: early stopping, grid search and test score use only pixels >= d; rerun the MLP grids
  - [ ] CNN: the same map and d, checked with the CNN's own distance curve; U-Net tiles inside blocks
  - [ ] Optional: block-bootstrap confidence interval on the test AUC from the saved predictions
- [ ] Future data in the real data's format: read with `read_pixel_table` on the same fixed grid, so the cell_ids match. Ask the colleague when and in what form
- [ ] Calibration: trained on 1:1 downsampled data, a model's probabilities run high (the colleague's report, p. 27: too high in every bin; NOTES 2026-11-19). Once our runs exist, plot predicted vs observed burn rate by probability bin from the saved validation predictions, then decide whether and how to correct before `predict.py` (the textbook correction over-corrects her bins; the user, 2026-12-16: decide from our own curves). ROC AUC is unaffected
- [ ] `predict.py`: trained run -> future burn-probability GeoTIFF on the grid in `data.yaml` (the colleague's master grid, `EDF-boreal-burn-risk-map\GIS\master_raster_grid.tif`: ours lines up with it exactly, as a window 192 rows down and 112 columns in; NOTES 2026-12-09)
- [ ] Future pixels have no labels: `table_to_tensors` and the prediction function need a no-label path
- [ ] Missing values in future files (the development data's future CSV had 254 rows with some): `read_pixel_table` refuses them, so drop those pixels (they become cells without data) or fill them first. `table_to_grid` refuses NaN too (one would spread to every patch that shows the cell)

## Real data (arrived 2026-12-08)

The integration (NOTES 2026-12-08, "Real data: integration"):

- [x] `configs/data.yaml` for the real data: the CSV, the grid fixed (1.2 km, ESRI:102001, 2,306 x 2,281), 125 variables, `carry_along` (PointID, NA_L3NAME, prop_burned). The old settings kept as `data_dev.yaml`, read by the scratch scripts only
- [x] `data/grid.py`: `read_pixel_table`, `cell_ids_from_xy`, `aspect_components` + tests; `run.py` reads the CSV; `verify_read_pixel_table.py` on the real file. Reviewed by the user 2026-12-09, with `reprex_cell_ids.py`
- [x] Aspect as `aspect_east` and `aspect_north`, both 0 for terra's flat code (Aspect 90 with Slope 0: 24,491 cells)
- [x] Ask the colleague: three rectangular holes in the data, inside the domain and empty of points: a 180 km square (rows 494-643, columns 925-1074) and two tilted rectangles further south-east, like satellite scenes; plus a straight-edged notch in the domain's north-east edge (rows ~650-800, columns ~1400-1500, the tilted rectangles' tilt; spotted by the user 2026-12-09), open to the outside, so the hole count missed it. A missing tile or scene in one source layer, its rows then dropped? The colleague is checking (2026-12-09). All four are inside the domain (their cells have PointIDs, the rows were dropped): data gaps, not the domain's outline (NOTES 2026-12-09). Until filled they are cells without data: no training pixels, no map. Map: `verify_read_pixel_table.py`, section 6; close-ups: `check_data_holes.py`. **Update (the user, 2026-12-11):** the colleague's regenerated file (on Z:, dated 2026-12-10) still has 3 of the 4 gaps, where the tcc source has no data: a data-source issue. The square is the one filled (`check_data_holes.py`, 2026-12-16). Closed: what remains is the tcc source's gap, nothing for us to do Checked 2026-12-11 (`explore.py`): their rows are dropped and the file has no missing values, so they are cells without a row, valid = 0 for the CNN, as any cell without data: nothing to add. They stay holes in the map until the source has tcc there
- [x] ysb: answered by the colleague's `Process standage.R` (NOTES 2026-12-09): years before 2010 since the last fire, 100 where no fire on record, min/max/mean of the 30 m cells in each 1.2 km cell; no label leak
- [x] Asked the colleague: ysb's fire record starts in 1972 in Canada (NFDB 1972-2020 file) but 1940 in Alaska (ALFD), so 100 means "no fire since 1972" on one side of the border and "since 1940" on the other, and 39-70 occurs only in Alaska. Intended? The NFDB log on Z: lists older Canadian polygons (Yukon from 1946, NWT 1965, BC 1917, AB 1931, SK 1945), not in the files there; even with them, start years would differ by province. Cap ysb at 38 everywhere (no fire since 1972)? Answer (2026-12-09): known; the team chose to accept the different record lengths and the uncertainty. We work with it as it is (the user doesn't like it). **Parked (the user, 2026-12-11):** keep ysb as delivered, so our models stay comparable with the colleagues', who use the same data; capping at 38 stays an option
- [x] `prop_burned`: answered by the colleague's `Calculate burned area.R` (NOTES 2026-12-09): share of the cell's 30 m cells burned at least once in 2010-2024; a reburn counts once
- [ ] Later, a modelling choice for the team, not a data question: `burned01` = `prop_burned` > 0.5 counts partly burned cells (5.4% of pixels) as unburned; a threshold sensitivity check, or the fraction itself as the target? (NOTES 2026-11-24)
- [x] Ask the colleague: the CSV's PointID is `master_raster_pointID.tif`'s value minus 1 at every point (the CSV counts from 0, the raster from 1). Just to know when linking back. Answer (the user, 2026-12-16): she suspects a 0- vs 1-based indexing difference too. No effect on us: positions come from x/y (`cell_id`), PointID is only carried along; add 1 when linking to her raster
- [ ] Later: future data (format, timing, a 15-year window like 2010-2024, the same points and master grid). Probably being processed, and may need the same correction as the historical gaps (the user, 2026-12-09)
- [x] Decided (the user, 2026-12-11): `data.yaml`'s grid stays as it is. It is the colleague's master grid, cropped to the points' extent; a point outside it would stop `read_pixel_table` (NOTES 2026-12-11)
- [x] Which predictors get a log before min-max scaling (`flowacc`: 1 to 56 million): `explore.py` flags 12 as skewed and 24 with far outliers (`runs/explore_data/`, NOTES 2026-12-11); the user to look through the histograms, then decide. `explore.py` reviewed by the user (2026-12-16). Decided 2026-12-16: `flowacc_log10` and `tpi_asinh` replace `flowacc` and `tpi` (`TRANSFORMED_VARIABLES` in `data/grid.py`), the rest unchanged; `forest` dropped (exactly decid + evergreen + mixed); 89 variables, 90 CNN channels (NOTES 2026-12-16)
- [x] Decide: the 35 fire-weather `_sum` columns are exact copies of their `_mean` once min-max scaled. Keep (the team's "all predictors"), or drop them so variable importance isn't shared between copies? NOTES 2026-12-11. Checked on the real data (2026-12-16): `_sum` = `_mean` x days in the season x 15 years in every pixel (annual 5,475 = 365 x 15; growing 4,125 = 275 x 15; spring and summer 1,380 = 92 x 15; autumn 1,365 = 91 x 15). The growing season is spring + summer + autumn (March to November): `growing_sum` = the three seasons' sums, to 1e-7. `annual_max` = `growing_max` in every pixel (ISI: 99.98%). The colleague's `Model.qmd` (Z:, `Code/`, 2026-12-11) drops the `_sum` columns and replaces the other 70 fire-weather columns by 50 principal components; it also drops `forest` and `ysb_min`. **Decided (the user, 2026-12-16): dropped** from `data.yaml`, as she does: 90 variables, 91 CNN channels
- [x] The update of 2026-12-10 keeps only cells with `forest` >= 20%: 1,311,645 pixels instead of 1,713,120; burned share 16.6% instead of 13.6% (NOTES 2026-12-11). Intended: the colleague made that correction on purpose (the user, 2026-12-16)
- [x] The source on the network drive is the definitive copy (the user, 2026-12-11). Reading it from WSL takes over an hour (1 GB in 31 minutes), so runs read a copy in `data/` made from Windows, and every read checks it against the source by size and modified time, stopping if they differ (`data/source.py`, `pixi run check-data`; `data_file.txt` in each run folder)
- [x] `data/explore.py` + tests, `pixi run explore` (the user, 2026-12-11: always explore first): summaries, flags, correlated pairs, histograms and a pixel map in `runs/explore_data/`. Rerun after every update of the source
- [ ] Move to the network computer for full-scale runs: WSL + pixi; mount the network drive by its UNC path (Z: is `\\10.60.2.10\FF_Lab`, from `net use`: `sudo mkdir -p /mnt/z && sudo mount -t drvfs '\\10.60.2.10\FF_Lab' /mnt/z`; the data then sit under `/mnt/z/personal_storage/...`, as in data.yaml's comment); `data_dir` to the source; copy Claude's memory folder (`~/.claude/projects/-home-asenaq-projects-EDF-DNN/`)
- [ ] Reading the CSV peaks at 8.4 GB of memory for a 1.0 GB table (pyarrow's float64 copy before the float32 cast). Fine here (29 GB); if the network computer has less, read with pyarrow's own column types, or keep a parquet copy. Update 2026-12-16: about 5 GB with 90 variables; a patch-CNN script 9-11 GB. One real-data job at a time on the laptop: four at once crashed WSL (NOTES 2026-12-16)
- [ ] Rung 1 of the CNN ladder, once the CNN is settled: focal means + MLP (the centre pixel's values plus the patch mean of each channel). If it matches the CNN, the CNN's gain was neighbourhood averages and the simpler model does the same job (NOTES 2026-12-08)

Retire the development data, once the integration is done (the user: the real data are definitive; 2026-12-09: no new work on the development data, and safest to have no reference to it):

- [x] Delete the development data and everything that refers to them, without regenerating their results (the user, 2026-12-11: new runs of everything on the real data replace them; NOTES keeps its history, marked by which data each entry used): the development-data run folders, `configs/data_dev.yaml`, the development files in `data/`, the raster readers in `data/grid.py` (`open_stack`, `crop_to_grid`, `to_pixel_table`) and their tests, and the scratch scripts' raster loading (they switch to `load_pixel_table`). Done 2026-12-16 (step D): the data files and the old run folders moved out of the repo to `~/edf_dnn_retired_2026-12-16/` (gitignored, so git can't restore them; the user deletes it when happy); `data_dev.yaml`, the raster readers and their 13 tests, and `manual_zone/reference/` deleted (in git history)
- [x] The plan, file by file (keep, convert or delete), once `explore.py` has run (done 2026-12-11). Scratch scripts that stay must read the historical table through `historical_table_path` or `load_pixel_table`, so the source check applies: 16 of them read the file directly now (`grep -l data_dir manual_zone/scratch/*.py`). `check_neighbour_labels.py` quotes the NOTES heading of 2026-12-04, renamed to "first runs on the development data". Decided (the user, 2026-12-16): convert all 14 scratch scripts that read the development data, and route the 4 that read the real file through `historical_table_path`
- [ ] If speed needs it, a development set cut out of the real grid (a block of rows and columns), not other data. Set in the scratch script or experiment that uses it, never in `data.yaml`, so it can't carry forward into a real run

Answered by the colleague (2026-12-08):

- [x] One `cell_id` + x/y in every product: x/y are in the table; `cell_id` comes from them on the fixed grid (PointID is a running count, not a cell number)
- [x] float32 rasters with band names: moot, the data come as one CSV with named columns
- [x] Decadal summaries: no; one historical period, 2010-2024, no date column
- [x] Management variables (frac_Critical, frac_Full, frac_Modified): dropped by the colleague as poor predictors
- [x] Forest mask: every pixel is forest (not water, rock, ...); `forest` itself can be under 20%
- [x] Cell size 1.2 km (an even multiple of the ABoVE cells); CRS ESRI:102001; flat cells get Aspect 90 (terra)
- [x] tpi = topographic position index; tci = topographic convergence index, from flow accumulation (like TWI)
- [x] Final variable set: all predictors (the team's plan); the future files must carry the same ones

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
- [x] Review of phase 4 before the CNN goes into `run.py` (user; scripts and results of 2026-12-03 to 05; done 2026-12-07), in this order:
  - [x] `reprex_cnn_layers.py`: the building blocks (a convolution checked by hand, padding and stride, pooling)
  - [x] `models/cnn.py`: `PatchCNN` against NOTES "Patch CNN: design (2026-12-03)". Check by hand: 231,265 weights at patch 15, hidden 128 (conv 26 -> 32 and 32 -> 64 with 3 x 3 kernels, two batch norms, 64 x 5 x 5 -> 128 -> 1)
  - [x] `tests/test_models.py`, the "Patch CNN" section from line 48; `pixi run test` passes
  - [x] `walkthrough_cnn.py`: side by side with `walkthrough_mlp.py`, only sections 4 (patches) and 5 (the model) differ. Check: a batch is (256, 26, 15, 15) = pixels, 25 predictors + the valid channel, rows, columns; about 48 s per epoch; ROC AUC 0.904 after 5 epochs
  - [x] `compare_cnn_batch_size.py`: weight updates per epoch = training pixels / batch size, rounded up (434 vs 28); the table in NOTES 2026-12-04 "first runs"
  - [x] `check_neighbour_labels.py` (new 2026-12-05): reproduces the leak numbers in the same NOTES entry (99.8%, 5.1 of 8 neighbours, 97%; 87% and 82% in 15 x 15; 210 of 225)
  - [x] `compare_mlp_cnn_blocked.py`: one blocked fold; the drops 0.913 -> 0.765 (MLP) and 0.979 -> 0.767 (CNN) and the distance table (NOTES "One blocked fold")
  - [x] `compare_models_blocked_cv.py`: the skip logic (`done`) and the per-model settings (`settings.get`); run section 3 on its own and compare with NOTES "Five blocked folds" and the weekend entry
  - [x] The NOTES entries of 2026-12-04 and 05, TODO phase 4, runbook item 6
- [x] Audit of everything so far, for bugs and drift (Claude, asked by the user, 2026-12-07; NOTES): distance curve now per fold (over 25 km revised), two NOTES sentences corrected, MLP epoch cap found, `table_to_grid` refuses NaN, crash guard reordered, tests 95 -> 123, docs drift fixed. Open items: "run.py fixes from the audit" below, aspect (real data)
- [x] CNN architecture: alternatives to the two-block `PatchCNN` (pool before block 2, more layers; user, 2026-12-07). Decided 2026-12-08: an ablation ladder on the CNNs, one component at a time (NOTES 2026-12-08)
  - [x] `reprex_centre_context.py` (scratch, drafted 2026-12-08, reviewed by the user 2026-12-10): rung 2 on made-up patches (global average pooling, position lost, the centre pixel, shapes, weight counts by hand: 37,985 at any patch size on the development data's 26 channels; 79,585 on the real data's 126 at the time, 65,025 on today's 91); its two choices: keep block 2's max pooling; the centre with all its channels
  - [x] `models/cnn.py` reviewed by the user (2026-12-10); comments updated to the real data's 126 channels (no code change); to 91 on 2026-12-16 (the `_sum` columns dropped)
  - [x] `figures_models.py` (scratch, 2026-12-10, reviewed by the user 2026-12-16): three figures in `runs/scratch_model_figures/`, drawn from the code (layers, shapes and weights by forward hooks; pixel counts from run.py's own split functions on the real labels): `pipeline.png` (test set, folds, scaling, downsampling, batches, epoch loop, early stopping, final model), `mlps.png`, `cnns.png`. Rerun after any model or data change (rerun 2026-12-16: 91 channels, the updated file; then the 0.2 / 4-fold split, the training folds' label now from `n_folds`)
  - [x] Rung 2 class in `models/cnn.py` + tests: `CentreContextCNN` (2026-12-08), registered like `PatchCNN`; both build their blocks with `convolution_blocks`, so they differ only in the head. Tests 123 -> 138, each new one checked by breaking the code on purpose
  - [x] Rungs 2 and 3 at patch 9 on blocked folds, the same settings for both, MLP as the yardstick; honest scores (epoch chosen on half of each validation fold's blocks, scored on the other half; also pixels >= 5 km from training). Script set up 2026-12-16 (`compare_models_blocked_cv.py`: logistic, MLP, `cnn_p9`, `centre_p9`, then each network from two more seeds; early stopping on half 1 of each validation fold's blocks, scores on half 2; distance bins to 100 km and beyond; the resume check compares the split too; one CNN grid in memory at a time). Launched 2026-12-16 15:42 with 89 variables (log `runs/scratch_blocked_cv.log`; results in `runs/scratch_blocked_cv/`); done 2026-12-17: neither rung beats the MLP or the logistic regression on blocked folds (logistic 0.784, MLP 0.783, rung 3 0.760, rung 2 0.747); the CNNs win only within ~10 km of training (NOTES 2026-12-17)
    - [x] Decide with the user what the result means for the CNN ladder and the U-Net (a regularised CNN? stop at per-pixel models? the team's view on place memory vs a future climate) before designing the U-Net. Decided 2026-12-17 (the user): blocked folds and repeated spatial cross-validation into `run.py`, the MLP tuned on them (full-scale grids in the background), one more regularised-CNN run, then the U-Net decision. The user expects spatial context to help, so the CNN is not dropped On the real data (the user, 2026-12-09: everything from now on on the real data; a square cut out of it for quick tests)
    - [x] Kept in mind when reading the result (2026-12-17: both rungs lost to the MLP, so the squeeze is one untested possible cause among others): block 1 squeezes the real data's 90 channels (91 at the time) into 32 maps at the first layer (32 was chosen for 26 channels). Rung 2's centre pixel skips that squeeze; rung 3's must pass through it and the max pooling. If rung 3 loses, the squeeze is one possible cause besides "position doesn't help". Many of the 90 variables are seasonal statistics of the same seven fire-weather indices, likely highly correlated, so 32 may well be enough
  - [x] Settings sorted into structure, grid and fixed for MLP, CNN and U-Net; pooling placement, kernel size and maps per block weighed (NOTES 2026-12-11). The user: the CNN structure as built is good enough to get on with; only rungs 2 vs 3 before moving on, the rungs below wait until an improvement is worth seeking
  - [ ] Rung 4a (wider): the winner at patches 15 and 21; pool before block 2 if it is `PatchCNN` (or pool twice, at patch 27 only: NOTES 2026-12-11)
  - [ ] Rung 4b (deeper, three blocks): only if the models underfit
  - [x] Tune the winning rung's settings (learning rate, hidden size, dropout, patch size). Started 2026-12-17: `configs/experiments/cnn_patch.yaml` (PatchCNN, patch 9: dropout 0.1/0.3/0.5 x weight decay 0.01/0.1 x learning rate 1e-3/5e-4/1e-4, the MLPs' dropout and learning rates; patch 15 would triple the cost, rung 4a)
- [x] `run.py` + `configs/experiments/cnn_patch.yaml`: the patch path in `prepare_loaders`, `patch_size` passed to the model and searched in the grid. Done 2026-12-17: `prepare_inputs` (scaler; for a CNN the scaled grid of every pixel) and `make_loader` (rows or patches) replace `prepare_loaders`; `patch_size` and `weight_decay` searched where listed; AdamW (= Adam at weight decay 0, checked bitwise); smoke test on the real data: 1.2 min per epoch at patch 9, 3.1 at 15, peak 9.1 GB (NOTES 2026-12-17)

- [ ] Background runs from a clean commit (the user commits first). Every grid: learning rate 1e-3/5e-4/1e-4 x dropout 0.1/0.3/0.5, `max_epochs` 1000 (the user, 2026-12-17); 18 settings, 216 trainings each. On the laptop, one at a time: each MLP ~14 h, `cnn_patch` ~3.8 days, ~5.5 days in all. Probably on hansenws2 instead (NOTES 2026-12-17): set up WSL there, time the CNN on its GPU, then decide which runs go side by side. Then: MLP vs regularised CNN on half 2 and by distance, the repeats' spread, d (item above), the U-Net decision

## run.py fixes from the audit (NOTES 2026-12-07): with `run.py` (a) and the CNN path

Found by the audit; none has affected a result yet. To do while `run.py` is open anyway.

- [x] A rerun deleted a finished run: every config said `overwrite: true`. Decided (the user, 2026-12-11): `overwrite: false` in the MLP configs (`dev_quick` keeps `true`: it is meant to be rerun)
- [x] `run.py` empties the run folder (`prepare_run_folder`) before it reads the data: with `overwrite: true`, an unmounted network drive deletes the previous run and then stops at the source check (it happened to `dev_quick`, 2026-12-16). Check the data first (`historical_table_path`), then prepare the folder. Fixed 2026-12-16 (the user's go): `main` reads the table first; test `test_a_run_stops_on_bad_data_before_touching_its_run_folder` (fails on the old order)
- [x] Resume after a crash (skip folds already in `cv_folds.csv`), which the docstring promises ("a crash loses only the fold in progress"): later, if a long run needs it. Done 2026-12-17 (long grids now): `--resume` keeps the trainings in `cv_folds.csv`, refuses changed configs or data file; cv_ files written whole (temporary name, then renamed), `cv_folds.csv` last. Checked on the real data: `dev_quick` stopped mid-training, resumed, `verify_run.py` passes
- [x] `--final-only` could compare the current data file with the run's `data_file.txt` (size and modified time), a stronger check than the one below. Done 2026-12-17: `train_final_model` refuses a changed `data_file.txt`
- [ ] `--final-only` doesn't update `git_commit.txt`, so the final model's code version isn't recorded (`mlp_two_layer` names a commit from before step (c) existed): write a second line, or `final_git_commit.txt`
- [x] `--final-only`'s "data changed" check only notices missing pixels: also compare the pixel count, and the labels or a checksum of the predictors against `splits.csv` (matters now: a regenerated file, e.g. with the holes filled, changes the pixels under a finished run). Done 2026-12-17: the data file check above, and `read_saved_splits` also refuses extra pixels
- [x] `PatchCNN.forward` accepts patches of the wrong size (a 10 x 10 input runs at `patch_size` 9, its centre off by one): check the input's height and width. The same for `CentreContextCNN` (it takes the centre from the input itself, but would still run on a wrong size). Done 2026-12-17: both CNNs refuse patches that aren't `patch_size` x `patch_size` (`check_patch_shape`; test for both)
- [ ] Tests: deleting `model.train()` in `train_one_epoch` passes every test (dropout and batch norm would be off from epoch 2): assert the model is in training mode during a batch
- [ ] Tests: `run.py`'s test runs never stop early and vary only the hidden size, so a wrong final epoch count (mean or max instead of median), a dropped learning rate or dropout, or skipping the downsampling all pass: a test grid that stops early and varies them
- [ ] Tests: the MLPs are checked for output shape only (an extra sigmoid would pass): check that they return logits, e.g. outputs outside 0-1 for large inputs, or against a hand-computed forward pass
- [x] `hold_out_test_blocks` makes `round(1 / test_fraction)` splits: 0.4 gives 2 (a 50% test set). Refuse a test_fraction whose 1 / fraction isn't close to a whole number. Done 2026-12-17 (within 0.05; tests for 0.4, 0.3, 0.15 refused and 0.25 kept)

## Phase 5: cluster (PBS scripts in `cluster_jobs/`, Casper GPU test, grid search as job array)

## Phase 6: Quarto reports from `runs/`

- [ ] If a burned/unburned map is ever needed: TSS-vs-threshold curve from saved validation predictions (see NOTES 2026-11-19)

## Benched

- GRU / CNN-GRU (no annual time series)
