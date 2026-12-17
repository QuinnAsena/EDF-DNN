# Runbook

My personal guide to setting up and working in EDF-DNN.

## Where things live

| What | Where |
|---|---|
| Repo | `~/projects/EDF-DNN` (WSL Linux filesystem, fast) |
| Python + all packages | `~/projects/EDF-DNN/.pixi/envs/default/` |
| Package list and versions | `pixi.toml` (what I ask for), `pixi.lock` (what got installed) |
| My own code | `src/edf_dnn/`, importable from anywhere as `edf_dnn` |
| Input data | `data/` (not in git): `model_ds_2010_2024.csv`, a copy of the colleague's file on the network drive, the definitive one (`source_dir` in `configs/data.yaml`); see "The data" below |

What every folder is for: [repo-description.md](repo-description.md).
ML terms: [glossary.md](glossary.md).

Open the repo from a WSL terminal with `code ~/projects/EDF-DNN`.
Avoid working from `/mnt/c/...`: the Windows drive is about 10x slower from WSL.

## The data

The definitive historical table is the colleague's, on the network drive:
`Z:\personal_storage\lora_storage\EDF burn risk\EDF-boreal-burn-risk-map\Datasets\model_ds_2010_2024.csv`.
Runs read a copy in `data/`, because reading the drive from WSL is far too
slow (1 GB in 31 minutes). Every read checks the copy against the source
first (size and modified time) and stops if they differ.

**When the colleague updates the file:**

1. Copy it with Windows Explorer from the `Datasets` folder on Z: into
   `\\wsl.localhost\Ubuntu\home\asenaq\projects\EDF-DNN\data\`, replacing the
   old copy. Explorer keeps the file's modified time, which the check
   compares. (Windows adds a small `...csv:Zone.Identifier` file beside it:
   harmless, can be deleted.)
2. `pixi run check-data`: "The copy matches the source".
3. `pixi run explore`, then read `runs/explore_data/summary.txt` and look
   through the histograms and `pixels_map.png`: what changed?

**The drive in WSL** is mounted at `/mnt/z`, and the mount is gone after
WSL restarts (or Windows reboots). If `ls /mnt/z` shows nothing, or a check
says "Can't find the source", mount it again:

```bash
sudo mkdir -p /mnt/z && sudo mount -t drvfs '\\10.60.2.10\FF_Lab' /mnt/z
```

## pixi essentials

```bash
pixi install              # build/refresh the environment from pixi.lock
pixi add xarray           # add a package (updates pixi.toml + pixi.lock)
pixi remove xarray        # remove a package
pixi update               # move packages to newer versions within the allowed ranges
pixi list                 # what's installed, with versions
pixi run python script.py # run a script with the project's Python
pixi run test             # run all tests (shortcut defined in pixi.toml)
pixi run ipython          # interactive Python console in the environment
pixi self-update          # update pixi itself
```

Rule of thumb: always go through `pixi run ...`. Plain `python` in a terminal
is Ubuntu's own Python, which has none of the packages.

On a GPU machine (e.g. NCAR Casper): `pixi install -e cuda`, then `pixi run -e cuda ...`.

## One-time VS Code setup

1. Ctrl+Shift+P → **Python: Select Interpreter** → choose
   `~/projects/EDF-DNN/.pixi/envs/default/bin/python`.
2. Ctrl+Shift+P → **Preferences: Open Workspace Settings (JSON)** (this
   creates `.vscode/settings.json` in the repo) and add:

   ```json
   "python.terminal.launchArgs": [
       "-m", "IPython", "--no-autoindent",
       "--ext=autoreload", "--InteractiveShellApp.exec_lines=%autoreload 2"
   ]
   ```

   This makes Shift+Enter send code to an IPython console with autoreload
   already switched on, so I never need to type `%load_ext autoreload` /
   `%autoreload 2` myself.
   Workspace, not User settings: User settings also apply to every other
   Python project (including Windows ones), which may not have IPython.
   `.vscode/` is gitignored, so redo this step after a fresh clone.
3. After a Python version change: `pixi run register-kernel` (for Quarto).

## Working interactively, R-style

- **Shift+Enter** runs the current line or selection, like Ctrl+Enter in RStudio.
- **Autoreload** (set up above) means edits to `src/edf_dnn/` apply on the next
  call without restarting the console, like `devtools::load_all()`.
  If the console was started some other way, type once:
  `%load_ext autoreload` then `%autoreload 2`.
- The console starts in the repo root, so paths like `data/...` work.
- **Stepping through a function**: copy its body into a file in
  `manual_zone/scratch/`, define its arguments by hand at the top, and run it
  line by line. Example: `manual_zone/scratch/verify_grid.py`.
- **Pausing inside a function**, like R's `browser()`: put `breakpoint()` on a
  line. Type variable names to inspect them, `n` for next line, `c` to continue,
  `q` to quit.
- **After an error**, type `%debug` in IPython to jump to the failing line with
  all its variables, like R's `traceback()` + `recover()`.
- Restart the console when things get weird: click the bin icon on the
  terminal, then Shift+Enter starts a fresh one.

## Running an experiment

A real grid takes hours, so start it in the background with a log file. The
log sits next to the run folder, not in it: `run.py` replaces that folder.
Commit first, so the run's `git_commit.txt` names a commit with no
uncommitted changes. Set Windows sleep to "never" while it runs: WSL pauses
when Windows sleeps.

```bash
nohup setsid pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml > runs/mlp_two_layer.log 2>&1 < /dev/null &
tail -f runs/mlp_two_layer.log            # one line per finished fold; Ctrl+C stops watching, not the run
ps aux | grep "[e]df_dnn.train.run"       # is it still running?
```

The MLP configs say `overwrite: false`: if the run folder exists, the run
stops before touching it. To redo a run on purpose, rename or delete its
folder first. `dev_quick` says `true`: it is meant to be rerun.
`--final-only` and `--resume` (below) don't delete anything.

If a run stops (a Windows update, a crash, `kill`), continue it with
`--resume`: it keeps the trainings in `cv_folds.csv`, reruns the one that
was in progress, then the rest. It refuses if `config.yaml` or
`data_file.txt` no longer match the configs and the data file (start a new
run then). Log to a second file, so the first stays:

```bash
nohup setsid pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml --resume > runs/mlp_two_layer_resumed.log 2>&1 < /dev/null &
```

Each run records the data file it read (size, modified time) in
`data_file.txt`, beside `config.yaml` and `git_commit.txt`.

The split is spatial: 200 km blocks, the test set fixed, the pool dealt
into folds and halves `n_repeats` times on shifted block grids (`data.yaml`).
Repeat 1 runs first for every setting, so `cv_folds.csv` filtered to
`repeat == 1` is the plain blocked result while the later repeats run. The
cv_ files score half 2 of each validation fold; `folds.parquet` holds each
pool pixel's fold, half and distance to training per repeat (join by
`repeat` and `cell_id`).

Several experiments, one after another (one real-data job at a time: the
table takes several GB per run), as one detached queue. Each writes its own
log; if one stops, the next still starts, and the stopped one can be resumed
afterwards:

```bash
nohup setsid bash -c 'for name in mlp_two_layer cnn_patch mlp_single mlp_tapered; do
  pixi run python -m edf_dnn.train.run configs/experiments/$name.yaml > runs/$name.log 2>&1
done' > /dev/null 2>&1 < /dev/null &
grep -h "^repeat" runs/*.log | tail -3        # the latest finished trainings
```

`nohup` and `setsid` detach the run from the terminal, so closing the
terminal (or VS Code) doesn't stop it. The cv_ files in the run folder are
rewritten after every fold, so they can be opened while the grid runs.

Step (c), the final model, runs at the end on its own. To run only step (c)
on a folder whose cross-validation has finished (e.g. a grid started before
step (c) existed), add `--final-only`:

```bash
pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml --final-only
```

## Checking the pipeline step by step

Scripts in `manual_zone/scratch/`, in pipeline order, to step through with
Shift+Enter. All read the real data through the source check (the network
drive must be mounted). Run one at a time: reading the table takes about
5 GB of memory, a patch script up to 11 GB, and two together have crashed
WSL (NOTES 2026-12-16). Times are on the laptop's CPU.

0. The real data's table: `reprex_cell_ids.py` (from a point's x/y to its `cell_id`, on a made-up 3 x 4 grid with a figure, then one real pixel; a few seconds); `verify_read_pixel_table.py` (the table read as `run.py` reads it: one pixel per row, `cell_id` and the x/y round trip, values matched by PointID, aspect's components, and a map of the cells with data; under a minute); `check_data_holes.py` (the two straight-edged holes left, and the filled square, up close on elevation, next to a lake; about 20 seconds)
1. `verify_grid.py`: inside `cell_ids_from_xy`, `aspect_components` and `read_pixel_table`, step by step, each compared with the function's own result (about 20 seconds)
2. `verify_splits.py`: test set, folds and downsampling, with maps (about 40 seconds)
3. `verify_normalise.py`: scaling (each variable on its own 0-1 scale; about 30 seconds)
4. Batching: `reprex_batches.py` (mini-batches, on ten made-up pixels); `reprex_patches.py` (cutting CNN patches by hand, on a made-up 5 x 6 grid); `verify_batching.py` (patches on the real data: grid round trip, patches on the map, every validation patch centre against the MLP's features, epoch timing; about 2.5 minutes, up to 11 GB)
5. `reprex_cnn_layers.py`: the CNN's building blocks on made-up numbers (a convolution checked by hand, padding and stride, pooling, where the centre pixel goes; a second); `reprex_cnn_learning.py`: the big picture (the patch is the predictors, the label is the centre pixel's), then a one-kernel CNN learning a hidden neighbourhood rule: random start, one learning step by hand, the learned kernel equals a logistic regression (about 15 seconds)
6. One fold, top to bottom: `walkthrough_mlp.py` (the whole MLP: `run.py`'s repeat 1, fold 1 by hand, blocks and halves, the same numbers as `runs/dev_quick`; about 2 minutes); `walkthrough_cnn.py` (the same for the patch CNN, 5 epochs, timed, with what a grid search would cost on the laptop; about 13 minutes, 134 s per epoch at patch 15); `check_neighbour_labels.py` (why random folds flatter the CNN: training labels around each validation pixel; about a minute). Not rerun in full on the real data yet (hours each; their loading and setup checked): `compare_cnn_batch_size.py` (CNN learning curves at batch size 256 and 4096); `compare_mlp_cnn_blocked.py` (MLP and CNN on one fold of whole blocks, with ROC AUC by distance to the nearest training pixel); `compare_models_blocked_cv.py` (CNN rung 2 against rung 3 at patch 9 on all blocked folds, with the logistic regression and the MLP, each network from three seeds; early stopping on half of each validation fold's blocks, scores on the other half; distance curve and scores at a cutoff d from the saved predictions in `runs/scratch_blocked_cv/`; resumes where it stopped, and refuses to resume if the data file, block size, split or variables changed; overnight). `compare_mlp_cnn_blocked.py`'s distance bins were chosen for 50 km blocks: revisit at 200 km
7. `verify_training.py`: training numbers against known answers (loss at start, memorising 64 pixels, logistic-regression baseline, early stopping; about 4 minutes)
8. `verify_run.py`: a finished run folder's files against each other and the data: split, blocks and repeats, labels, metrics on half 2 and half 1, summary, history, distances, the final model (`runs/dev_quick/` by default; about 2 minutes)
9. `verify_blocks.py`: spatial cross-validation with the package's `data/blocks.py`: blocks, test blocks and folds with maps, distance to the nearest training pixel, block sizes of 50, 100 and 200 km compared, and `test_fraction` 0.1 against 0.2 over shifted block grids (about 2 minutes)
10. `figures_folds.py`: the folds at 200 km as figures, in `runs/scratch_fold_figures/`: where one round's pixels go (test, validation, training kept and dropped by balancing) for `test_fraction` 0.1 and 0.2 with 5 or 4 folds; a map of every round; one round on a block grid shifted 100 km (under a minute)
11. `time_cnn_epoch.py`: one CNN epoch on this machine's device (`cnn_patch.yaml`, repeat 1, fold 1, trained for 1 epoch and then 2: one epoch, the fixed cost per training, an estimate for the whole grid, peak memory). For choosing where `cnn_patch` runs; written for hansenws2's GPU (`pixi run -e cuda python manual_zone/scratch/time_cnn_epoch.py`), not run yet (about 5 minutes on the laptop CPU)

The tests for one stage: `pixi run pytest tests/test_splits.py -v`.

## R to Python cheat sheet

| R | Python |
|---|---|
| `str(x)` / print | `x` (just type the name) |
| `dim(x)` | `x.shape` |
| `names(df)` | `df.columns` |
| `df[["tcc_mean"]]` | `df["tcc_mean"]` |
| `hist(df$tcc_mean)` | `df["tcc_mean"].hist()` |
| `head(df)` | `df.head()` |
| `readr::read_csv(f, col_select = c(a, b))` | `pd.read_csv(f, usecols=["a", "b"], engine="pyarrow")` |
| `terra::cellFromXY(r, xy)` | `cell_ids_from_xy(x, y, grid)` (`edf_dnn.data.grid`) |
| `summary(df)` | `df.describe()` |
| `class(x)` | `type(x)` |
| `?fun` | `fun?` (IPython) |
| `ls()` | `%whos` (IPython) |
| `x[1]` | `x[0]` (Python counts from 0) |
