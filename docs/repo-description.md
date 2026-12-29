# Repo description

Where everything lives, and what each part is for. For progress see
[TODO.md](TODO.md); for setup and commands see [runbook.md](runbook.md).

## The map

```
EDF-DNN/
├── CLAUDE.md, README.md    project description; README is what GitHub shows
├── pixi.toml, pixi.lock    the environment: packages asked for / exact versions installed
├── pyproject.toml          makes src/edf_dnn importable as `edf_dnn`; pytest settings
├── configs/                settings, not code
│   ├── data.yaml           the data: file, grid, variables, fold settings (shared by all runs)
│   └── experiments/        one YAML per experiment: model and hyperparameters
│                           (mlp_single, mlp_two_layer, mlp_tapered, cnn_patch; dev_quick for building code only)
├── src/edf_dnn/            all the real code
│   ├── data/               point table -> pixels or patches -> tensors
│   ├── models/             network architectures
│   ├── train/              training loop, validation, metrics, run.py
│   ├── report/             tables and figures for the reports, read from runs/
│   └── predict.py          trained model -> future burn-probability GeoTIFF
├── tests/                  automated checks (`pixi run test`)
├── runs/        (gitignored)  outputs: one folder per experiment, its .log beside it;
│                              scratch_* folders from scratch scripts
├── cluster_jobs/           job scripts for the NCAR cluster
├── reports/                Quarto .qmd reports
├── data/        (gitignored)  the copy of the historical table (CSV) the runs read, and the older table
├── docs/                   notes, TODO, plan, report plan, runbook, this file, glossary
└── manual_zone/            my area
    ├── scratch/            learning and verification mini scripts, on the real data
    ├── artifacts/          reference diagrams (CNN, MLP, U-Net)
    └── lora/               the colleague's model report (PDF)
```

Files in `src/` that only contain a docstring are skeletons: the docstring
says what will go there.

## Inside `src/edf_dnn/`

| Folder or file | What it does |
|---|---|
| `data/source.py` | The historical table's source (the colleague's file on the network drive) and the copy in `data/` that runs read: every read checks the copy's size and modified time against the source and stops if they differ, or with a plain message if the drive isn't mounted (`pixi run check-data`); with `data_dir` = `source_dir`, runs read the source itself |
| `data/explore.py` | Explores the historical table as the file has it: per-column summaries and flags, columns checked against `data.yaml`, correlated predictor pairs, histograms, a map of the cells with a row; into `runs/explore_data/` (`pixi run explore`, after every update of the source) |
| `data/grid.py` | Reads the point table (`read_pixel_table`): only the configured columns, `cell_id` from x/y on the grid fixed in `data.yaml`, aspect as east and north components, and a variable named `<column>_log10` or `<column>_asinh` made from its column; refuses points that don't fit the grid and missing values. `grid_array` puts values back on the grid by `cell_id` (for maps, and `predict.py`'s GeoTIFF). |
| `data/splits.py` | Downsampling of the training pixels (used by `run.py`); the random, stratified test set and folds, kept for scratch scripts (`run.py` uses `data/blocks.py`) |
| `data/blocks.py` | Spatial blocks (shifted for repeats), the test set and folds of whole blocks, distance to training; `run.py`'s split (`make_splits`) |
| `data/normalise.py` | Save and load the `MinMaxScaler` fitted on training pixels (`scaler.pkl` in each run) |
| `data/batching.py` | Pixels to tensors (`table_to_tensors`); scaled predictors back on the grid (`table_to_grid`) and one patch per pixel for the CNN (`PatchDataset`); overlapping tiles for the U-Net, labelled only where they may learn, and stitched back at prediction (`TileDataset`); mini-batches (`batch_loader`) |
| `models/mlp.py` | The MLPs from geocomp-2025 (single, two-layer, tapered) |
| `models/cnn.py` | `PatchCNN`: two convolution blocks, 3 x 3 max pooling, the MLPs' dense head; `CentreContextCNN`: the same blocks, global average pooling plus the centre pixel's values, dense head. One logit per patch |
| `models/unet.py` | `UNet`: three levels of two convolution blocks and 2 x 2 pooling down, bilinear upsampling and skip connections up; one logit per cell of the tile |
| `train/loop.py` | `choose_device` (and `set_float_precision`: TF32 for convolutions only), `MaskedBCEWithLogitsLoss` (the U-Net's loss, over labelled cells only), `train_one_epoch`, `predict_probabilities` (per-pixel probabilities), `fit` (early stopping on validation ROC AUC) |
| `train/metrics.py` | One function for all metrics (ROC AUC, average precision, Brier and its skill score, log loss, recall, specificity, precision, TSS) |
| `train/calibration.py` | `undo_downsampling`: the fixed correction that puts a 1:1-trained model's probabilities back on the real burned share (the MLPs and the CNN; not the U-Net) |
| `train/thresholds.py` | Yes/no maps from probabilities: `choose_threshold` (rules: 0.5, as many as burned, maximum TSS, a cost ratio), `threshold_rules` (chosen on one set of pixels, scored on another), `confusion_counts`, `outcomes` (caught, missed, false alarm, correctly left out) |
| `train/run.py` | The one command that runs an experiment from its config file: `pixi run python -m edf_dnn.train.run configs/experiments/<name>.yaml`. MLPs, the patch CNNs and the U-Net; blocked folds with validation halves and repeats, `--resume` after a stop, `--final-only`; step (d), the ensemble of 5 random starts on every fold (`--ensemble-only`) |
| `report/runs.py` | What a run folder holds, as numbers: progress, ranked settings, the fold table, and the metric calculations behind the report's figures (confusion counts, threshold sweep, calibration bins, no-skill scores), on `compute_metrics`' definitions; the ensembles' probability level before and after the correction for downsampling (`calibrated_ensemble`); every pool pixel's calibrated ensemble prediction from the round that didn't train on it (`out_of_fold_predictions`) and the threshold rules on them (`threshold_rules_table`) |
| `report/figures.py` | The reports' figures (fold maps, learning curves, ROC and precision-recall curves, confusion matrix, threshold and calibration plots; maps of probability, outcomes and change), in the scratch figures' dark colours |
| `report/sections.py` | Blocks of markdown that a report's `output: asis` chunks print: one line in the `.qmd` per table or set of tabs |
| `predict.py` | Applies a trained run to the future grid and writes a GeoTIFF |

Folds and scaling sit in `data/` because they decide what the model is
allowed to see.

## The other folders

- **`configs/`**: every setting that defines a run, so nothing is hard-coded
  in the scripts. Replaces the constants at the top of the old `train.py` and
  the one-folder-per-variant `run.py` files.
- **`runs/`**: replaces the old `model_out/` and `checkpoints/` folders. Each
  experiment writes one folder, `runs/<name>/`, with a copy of its config, the
  metrics, the trained weights and the scaler, so every result records what
  produced it; its log (`runs/<name>.log`) sits beside it, since a rerun
  replaces the folder. Scratch scripts that save results use `runs/scratch_*/`
  (e.g. `scratch_blocked_cv/`, from `compare_models_blocked_cv.py`;
  `scratch_read_pixel_table/`, from `verify_read_pixel_table.py`).
- **`cluster_jobs/`**: PBS scripts, the small shell files submitted to the
  queue on NCAR Casper or Derecho (`qsub job.pbs`). Each one says, for
  example, "give me a GPU for 2 hours and run `run.py` with this config".
- **`reports/`**: Quarto `.qmd` files. They only read finished results from
  `runs/` and never train anything, so rendering is fast.
  `modelling_process.qmd` (draft, 2026-12-17) describes how a model is
  trained and scored: the blocked split, the rounds, the validation halves,
  what each model sees, the final model. `training_results.qmd` (draft,
  2026-12-18) shows the runs: models, folds, each grid's results and every
  metric; its tables and figures come from `src/edf_dnn/report/`, so
  rendering it again updates them.
- **`tests/`**: small automated checks on tiny made-up data, run with
  `pixi run test`. If they pass, the code still does what it promised.
- **`manual_zone/`**: mine. `scratch/` holds scripts for stepping through code
  line by line and checking it on the real data; `artifacts/` holds
  reference diagrams; `lora/` the colleague's model report.

## How a training run flows

```
configs/experiments/x.yaml
        │
        ▼
train/run.py ── data/source.py ───── the historical table on the network drive (Z:)
        │       data/grid.py         the historical table -> pixels with cell_id
        │       data/blocks.py       test set, folds and halves of whole blocks, per repeat
        │       data/splits.py       downsampling
        │       data/normalise.py    scaling from training pixels only
        │       data/batching.py     pixels or patches as tensors, in mini-batches
        │       models/...           the network
        │       train/loop.py        fit, validate, early stopping
        │       train/metrics.py     scores
        ▼
runs/x/  (config, git commit, splits and folds, metrics, predictions, weights, scaler)
        │
        ├──► report/ ──► reports/*.qmd   plots and tables
        └──► predict.py             future burn-probability GeoTIFF
                                    (MLPs and CNN: corrected for 1:1 training, train/calibration.py)
```

## Old repo to new repo

| geocomp-2025 | EDF-DNN |
|---|---|
| `src/models.py` | `src/edf_dnn/models/mlp.py` |
| `src/data.py` | `src/edf_dnn/data/` |
| `src/train.py` | `src/edf_dnn/train/` |
| Constants in `train.py` + one `run.py` folder per variant | One YAML in `configs/experiments/` per variant |
| `mlp_*/model_out/`, `mlp_*/checkpoints/` | `runs/<experiment>/` |
| `mlp_*/*.qmd` | `reports/` |
| `cnn_2d/spatial_*` scripts | `src/edf_dnn/data/grid.py` |
| (none) | `cluster_jobs/` |
