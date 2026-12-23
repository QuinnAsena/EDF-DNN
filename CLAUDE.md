# CLAUDE.md

Durable reference for this repo. For "what's been tried and why" see
[docs/NOTES.md](docs/NOTES.md); for open work see [docs/TODO.md](docs/TODO.md).
Keep this file free of status updates: it describes what is stable.

## Project

Burn-risk mapping with deep neural networks for an EDF project. Binary target
`burned01` (burned share of the cell > 0.5) on a 1.2 km grid over the NASA
ABoVE domain (Alaska and western Canada; CRS ESRI:102001). Models are trained
on historical drivers (2010-2024) and applied to CMIP6 future-climate drivers
to project burn probability.

Scope: 2D spatial data only. Models: MLP (per pixel), patch CNN, U-Net.
Time-series models (GRU, CNN-GRU) are benched: no annual data exist.

Successor to the geocomp-2025 repo, which holds the original MLP
experiments and reference code.

## Environment

- [pixi](https://pixi.sh), conda-forge, `linux-64`, Python 3.13.
- Repo lives in the WSL Linux filesystem (`~/projects/EDF-DNN`), not `/mnt/c`:
  the Windows drive is roughly 10x slower to read from WSL.
- Two environments: `default` (CPU PyTorch, local) and `cuda` (GPU PyTorch, for
  NCAR Casper/Derecho; install there with `pixi install -e cuda`).
- The package `src/edf_dnn` is installed in editable mode, so `import edf_dnn`
  works from anywhere. Never use `sys.path.insert`.
- `pixi run test` runs pytest. `pixi run register-kernel` registers the
  "EDF-DNN" Jupyter kernel for Quarto; re-run after a Python version change.
- Runs read the historical table where `data_dir` in `data.yaml` says: the
  colleague's source on the network drive (Z:, mounted at `/mnt/z`, a mount
  that is gone after WSL restarts), or a copy in `data/` (runbook, "The
  data", says which and why). `pixi run check-data` checks it is there (or,
  if `data_dir` names a copy of `source_dir`, that the copy matches it);
  `pixi run explore` summarises the table into `runs/explore_data/`.

## Layout

| Path | Purpose |
|---|---|
| `src/edf_dnn/data/` | the data copy checked against its source, exploring the table, reading the point table onto the grid, test set and folds, scaling, batching (Datasets and loaders) |
| `src/edf_dnn/models/` | architectures; all return raw logits |
| `src/edf_dnn/train/` | training loop, metrics, `run.py` entry point |
| `src/edf_dnn/report/` | tables and figures for the reports, read from `runs/` |
| `src/edf_dnn/predict.py` | trained run -> future burn-probability GeoTIFF |
| `configs/` | `data.yaml` (the data, shared by every run) and one YAML per experiment |
| `tests/` | pytest on tiny synthetic data |
| `runs/` | gitignored; one folder per experiment with config, metrics, checkpoints (its log beside it); `scratch_*` folders hold scratch-script results |
| `cluster_jobs/` | PBS scripts for Casper/Derecho |
| `reports/` | Quarto output; reads only from `runs/`, through `src/edf_dnn/report/` |
| `data/` | gitignored; a copy of the historical table `model_ds_2010_2024.csv` that the runs read (their saved configs name it, so `--final-only` and `--ensemble-only` on them need it), and older tables under their archive names. Whether runs read it or the colleague's file on the network drive: `data_dir` in `data.yaml` |
| `docs/` | NOTES, TODO, plan snapshot, runbook, repo description, ML glossary |
| `manual_zone/` | the user's area: `scratch/` (learning and verification scripts, on the real data), `artifacts/` (reference diagrams), `lora/` (the colleague's model report) |

## Conventions

- Select variables (table columns, raster bands) by name, never by position.
- Every pixel carries `cell_id` and x/y; never link tables by row order.
  `cell_id` comes from x/y on the grid fixed in `data.yaml`
  (row x n_columns + column + 1, counted row by row from the top left), so
  historical and future files number their cells the same way.
- Scaling statistics and class balancing come from training folds only.
- Explore the data before modelling: `pixi run explore` after every update
  of the source file, then look at the summary and histograms.
- Use mini-batches via DataLoader and move tensors to `device`, so code runs
  unchanged on CPU or GPU.
- Readable variable names (`hidden_size`, not `hid`), and comments that
  explain the why, including a sentence on neural-network idioms.
- Quarto `.qmd` for reports; no Jupyter notebooks.
- Fixed random seed `1984`.
- When a new ML term enters the code, add it to [docs/glossary.md](docs/glossary.md).
- Folder or file moves are reflected in [docs/repo-description.md](docs/repo-description.md).
