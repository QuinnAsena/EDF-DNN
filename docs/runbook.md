# Runbook

My personal guide to setting up and working in EDF-DNN.

## Where things live

| What | Where |
|---|---|
| Repo | `~/projects/EDF-DNN` (WSL Linux filesystem, fast) |
| Python + all packages | `~/projects/EDF-DNN/.pixi/envs/default/` |
| Package list and versions | `pixi.toml` (what I ask for), `pixi.lock` (what got installed) |
| My own code | `src/edf_dnn/`, importable from anywhere as `edf_dnn` |
| Input data | `model_ds_2010_2024.csv`, the colleague's file on the network drive (Z:, mounted at `/mnt/z`); for now (2026-12-23) runs read the identical copy in `data/` (not in git; `data_dir` in `configs/data.yaml`), since she has archived it while she makes a new table. See "The data" below |

What every folder is for: [repo-description.md](repo-description.md).
ML terms: [glossary.md](glossary.md).

Open the repo from a WSL terminal with `code ~/projects/EDF-DNN`.
Avoid working from `/mnt/c/...`: the Windows drive is about 10x slower from WSL.

## Setting up a new machine

Done in this order on hansenws2 ("Cuddles", Threadripper + RTX 4060 Ti) on
2026-12-18, from a fresh WSL Ubuntu. Every command goes in the WSL (Ubuntu)
terminal. If WSL won't start at all, see "When WSL won't start" below.

- **Check the GPU** (GPU machines only). WSL uses the Windows NVIDIA driver;
  nothing to install in Linux. This should list the card:

  ```bash
  nvidia-smi
  ```

- **Install pixi, inside Linux** (a Windows pixi can't build the `linux-64`
  environments). Use the laptop's version, from `pixi --version` there: a
  newer pixi may rewrite `pixi.lock`, and runs would then record
  "uncommitted changes: yes".

  ```bash
  cd ~
  curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=v0.83.0 bash
  ```

  Close and reopen the terminal, then check it says `pixi 0.83.0`:

  ```bash
  pixi --version
  ```

- **Get the code**, into the Linux filesystem (not `/mnt/c`). The last
  command should name the latest commit on GitHub:

  ```bash
  mkdir -p ~/projects && cd ~/projects
  git clone https://github.com/QuinnAsena/EDF-DNN.git
  cd EDF-DNN
  git log --oneline -1
  ```

- **Build the environments** (the cuda one downloads a few GB). The last
  command should print nothing: `pixi.lock` untouched.

  ```bash
  pixi install
  pixi install -e cuda
  git status --short
  ```

  `pixi install -e cuda` on GPU machines only.

- **Check PyTorch sees the GPU**: it should print `True` and the card's name.

  ```bash
  pixi run -e cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```

- **Get the data**: mount the network drive, then check. Expect "Runs read
  the source itself, and it is there", and a clock on EST: run records note
  the file's modified time in local time, so another time zone would make
  the same file look different between machines.

  ```bash
  sudo mkdir -p /mnt/z && sudo mount -t drvfs '\\10.60.2.10\FF_Lab' /mnt/z
  pixi run check-data
  date
  ```

  On a machine that reads the drive slowly, use a copy instead ("The data").

- **Run the tests**: all should pass.

  ```bash
  pixi run test
  ```

- **Optional extras**:
  - `pixi run register-kernel`, to render the reports on this machine;
  - "One-time VS Code setup" below;
  - Claude's memory: copy `~/.claude/projects/-home-asenaq-projects-EDF-DNN/memory/`
    from the laptop, after Claude Code has been opened once in the repo here.
    The folder name comes from the repo's path, so it is the same when the
    user and path are.

- **Time a CNN epoch before starting a grid** (GPU machines):

  ```bash
  pixi run -e cuda python manual_zone/scratch/time_cnn_epoch.py
  ```

  Treat its estimate as a lower bound: on hansenws2 it predicted about 1 min
  per training, and the first real one took 2.2 min.

- **Start a grid in tmux**, so it survives the terminal closing (see also
  "Running an experiment"). `runs/` isn't in a fresh clone (gitignored), and
  `git status --short` must print nothing, so the run records
  "uncommitted changes: no":

  ```bash
  git status --short
  mkdir -p runs
  tmux new -s cnn
  pixi run -e cuda python -m edf_dnn.train.run configs/experiments/cnn_patch.yaml > runs/cnn_patch.log 2>&1
  ```

  - Ctrl-b then d detaches: the run goes on.
  - `tmux attach -t cnn` goes back to it.
  - `tail -f runs/cnn_patch.log` watches; Ctrl-c stops watching, not the run.
  - If `tmux` isn't there: `sudo apt install tmux`.

- **Leave it running**:
  - Disconnect from Remote Desktop, or lock the screen (Win+L). Never sign
    out: that ends the Windows session, WSL, and the run.
  - Set sleep to "never".
  - Don't `git pull` while a grid runs: a `--resume` should continue on the
    same code.
  - After a restart: mount Z: again (above), then the same command with
    `--resume` ("Running an experiment").

## When WSL won't start (error 0x80070569)

If opening Ubuntu, or `wsl` in PowerShell, fails with

```
Wsl/Service/CreateInstance/CreateVm/HCS/0x80070569
Logon failure: the user has not been granted the requested logon type at this computer.
```

WSL 2 runs inside a small Hyper-V virtual machine, which Windows starts
under a built-in account, `NT VIRTUAL MACHINE\Virtual Machines`. That account
needs the "Log on as a service" right. On a domain computer, a domain Group
Policy can set that list without it; local admin rights can't override a
domain policy. This is what blocked hansenws2 until IT fixed it on
2026-12-18.

**To check:** open PowerShell as administrator (Windows key, type
PowerShell, right-click → Run as administrator), then:

1. Run `secpol.msc`. Go to Security Settings → Local Policies → User Rights
   Assignment, and double-click "Log on as a service".
   - `NT VIRTUAL MACHINE\Virtual Machines` missing from the list: that's
     the cause.
   - "Add User or Group" greyed out: a domain policy sets the list, so IT
     has to fix it.
2. Find the policy's name, to pass on to IT. Run these as two separate
   commands:

   ```powershell
   mkdir C:\temp
   gpresult /scope computer /h C:\temp\gp.html
   ```

   Open `C:\temp\gp.html` in a browser and search for "Log on as a
   service": the "Winning GPO" column names the policy (on hansenws2: the
   Default Domain Policy).
3. See who can edit it: `net group "Domain Admins" /domain` lists the
   domain admins. On our domain that's central IT, not the lab's compute
   manager.
4. Harmless to try meanwhile: `gpupdate /force`, then `wsl`. Microsoft says
   this sometimes clears the error for a while, but not reliably.

**The fix, for IT:** add `NT VIRTUAL MACHINE\Virtual Machines` (SID
`S-1-5-83-0`) to "Log on as a service" in that policy (Computer
Configuration → Policies → Windows Settings → Security Settings → Local
Policies → User Rights Assignment), keeping the existing entries. Then run
`gpupdate /force` on the machine. Done when `secpol.msc` lists the group
and `wsl` starts. Source: Microsoft Learn, "Starting or live migrating
Hyper-V VMs fails with 0x80070569".

## The data

The definitive historical table is the colleague's, on the network drive:
`Z:\personal_storage\lora_storage\EDF burn risk\EDF-boreal-burn-risk-map\Datasets\model_ds_2010_2024.csv`.

Runs read a copy of it in `data/` (`data_dir: data`, with `source_dir` on
the drive, in `configs/data.yaml`; since 2026-12-23). Every read first
checks the copy against the source (size and modified time) and stops if
they differ. So every model of a rerun reads the same table, and a new
version of hers stops the next run instead of mixing two tables. The drive
must be mounted (below); `pixi run check-data` says "The copy matches the
source".

Her table of 2026-12-23 summarises the topography over each cell (mean,
min and max) and has no ecoregion. It replaced the table of 2026-12-10
(topography at the cell centre), which every run before 2026-12-23 read:
that one is in her `Datasets\archive\` and in `data/` as
`model_ds_2010_2024_topo_singlepoint.csv`, and the run folders made from it
are in `runs/old_data_2026-12-10/` (NOTES 2026-12-23). From 2026-12-21 to
12-23 runs read her file on the drive directly; before that, on the laptop,
a copy, because the laptop reads the drive from WSL far too slowly (1 GB in
31 minutes).

**When the colleague updates the file:**

1. Keep the old copy under a new name (`mv data/model_ds_2010_2024.csv
   data/model_ds_2010_2024_<what it was>.csv`): runs made from it name it.
2. Copy hers keeping its modified time, then check:
   ```bash
   cp --preserve=timestamps "/mnt/z/personal_storage/lora_storage/EDF burn risk/EDF-boreal-burn-risk-map/Datasets/model_ds_2010_2024.csv" data/
   pixi run check-data
   ```
3. `pixi run explore`, then read `runs/explore_data/summary.txt` and look
   through the histograms and `pixels_map.png`: what changed? (Move the
   last summary aside first if it should be kept.) New or renamed columns go
   into `variables` in `configs/data.yaml`: a variable named
   `<column>_log10` or `<column>_asinh` is made from that column on reading,
   and `aspect_east`/`aspect_north` from `Aspect` and `slope_min`
   (`data/grid.py`).
4. Expect to rerun every model on it.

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
   "python.defaultInterpreterPath": "/home/asenaq/projects/EDF-DNN/.pixi/envs/default/bin/python",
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

   **If Shift+Enter fails with `/usr/bin/python3: No module named IPython`**
   (it happened on Cuddles): VS Code started Ubuntu's own Python. The cause
   was a line `"python-envs.defaultEnvManager": "ms-python.python:system"`
   in `.vscode/settings.json`. The Python Environments extension ranks that
   setting above both `python.defaultInterpreterPath` and the interpreter
   chosen in step 1. Delete the line, run **Developer: Reload Window**,
   trash the old Python terminal (bin icon), and press Shift+Enter again.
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

Step (d), the ensemble, runs after step (c): the best setting from 5
random starts on every fold of every repeat (60 models), their test
predictions averaged and scored once. To run only step (d) on a folder
whose cross-validation has finished (e.g. the four grids that finished
before step (d) existed), add `--ensemble-only`. Each training is saved in
`ensemble/` as it finishes, so the same command started again after a stop
trains only what is missing. On hansenws2's GPU (`-e cuda`), roughly 2
hours for `cnn_patch` (1.5-3.5 minutes per training) and 25-30 minutes per
MLP (0.3-0.5 minutes per training). After each ensemble,
`manual_zone/scratch/verify_ensemble.py` checks its files (5-10 minutes):

```bash
nohup setsid bash -c 'for name in cnn_patch mlp_two_layer mlp_single mlp_tapered; do
  pixi run -e cuda python -m edf_dnn.train.run configs/experiments/$name.yaml --ensemble-only > runs/${name}_ensemble.log 2>&1
  pixi run -e cuda python manual_zone/scratch/verify_ensemble.py runs/$name > runs/${name}_verify_ensemble.log 2>&1
done' > /dev/null 2>&1 < /dev/null &
grep -h "^repeat" runs/*_ensemble.log | tail -3           # the latest finished trainings
grep -H "FAILED\|checks passed" runs/*_verify_ensemble.log   # each ensemble's checks, once verified
```

The U-Net (`unet.yaml`) runs the same way, all four steps in one go, on
the GPU (about 13 hours for the grid search, an hour for the ensemble),
then its check:

```bash
nohup setsid bash -c 'pixi run -e cuda python -m edf_dnn.train.run configs/experiments/unet.yaml > runs/unet.log 2>&1
  pixi run -e cuda python manual_zone/scratch/verify_ensemble.py runs/unet > runs/unet_verify_ensemble.log 2>&1
' > /dev/null 2>&1 < /dev/null &
grep -h "^repeat" runs/unet.log | tail -3
```

`unet_wide.yaml` (2026-12-28) is the U-Net's grid widened past the first
one's edges, with its depth (`levels`) as a new axis: 96 settings, about
13-15 hours. The same command with `unet_wide` in place of `unet`; from a
separate checkout (below) when the tree is being edited meanwhile.

Each log prints start 1 beside the grid search's own training of that fold
(the same seed and pixels). On the same device they match: `cnn_patch`'s
grid search ran on this GPU. The MLPs' ran on the laptop's CPU, whose
arithmetic differs slightly, so theirs land close (ROC AUC within about
0.01) but not equal, and on a flat half-1 curve the best epoch can move far
(14 against 74 in the pre-launch check, NOTES 2026-12-22).

### Running while you edit: a separate checkout

`run.py` records whether the tree is clean when a run starts and again
when step (d) starts, hours later. To keep editing (a report, say) while a
run goes, run it from a separate checkout of the commit instead: a git
worktree, its own pixi environment (made from the pixi cache in seconds),
and links to this tree's `data/` and `runs/`, so it reads the same data
copy and writes its run folder here. The links aren't ignored by
`.gitignore` (`/data/` matches folders only), so the run's git calls get an
exclude file naming them through `GIT_CONFIG_*` variables:

```bash
git worktree add --detach ~/projects/EDF-DNN-side-runs <commit>
cd ~/projects/EDF-DNN-side-runs
ln -s ~/projects/EDF-DNN/data data && ln -s ~/projects/EDF-DNN/runs runs
printf '/data\n/runs\n' > ~/projects/side-runs-exclude
pixi install -e cuda
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.excludesFile GIT_CONFIG_VALUE_0=~/projects/side-runs-exclude
git status --porcelain                  # must print nothing
nohup setsid bash -c '...the run as above...' > /dev/null 2>&1 < /dev/null &
```

Afterwards: `git worktree remove ~/projects/EDF-DNN-side-runs` (from this
tree) removes the checkout; the run folder stays in `runs/`. First used for
`cnn_patch_unbalanced` (2026-12-28): the CNN's chosen setting with
`balance: false`, a side check on 1:1 downsampling (NOTES 2026-12-28).

### Sharing Cuddles with the GAMs: memory

The GAMs run on the Windows side and have peaked at 224 of the 256 GB
(steadier around 136 GB). WSL may take up to 125 GB (half, the default: there's
no `.wslconfig`), and Linux keeps file cache Windows can't take back quickly,
so together they can run Windows out of memory. The crash of 2026-12-29 may
have been that, though Windows logged no cause (NOTES 2026-12-29).

- **Log memory** while runs go: `manual_zone/scratch/memory_log.sh` writes
  Windows' free memory, the R processes, WSL's virtual machine and WSL's own
  use to `runs/scratch_memory_log.csv` once a minute (start line in its header).
- **Measure a run's peak** by starting it under `/usr/bin/time -v`: the line
  "Maximum resident set size" at the end of its log is the peak, in KB.
- **Cap WSL** once a peak is known: `C:\Users\asenaq\.wslconfig` with
  `[wsl2]` and `memory=32GB` (the peak plus a margin), then `wsl --shutdown` in
  Windows PowerShell, which ends every WSL program and VS Code's WSL window,
  and unmounts Z:. At the cap, Linux stops the run (it resumes) instead of
  Windows freezing.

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
8. `verify_run.py`: a finished run folder's files against each other and the data: split, blocks and repeats, labels, metrics on half 2 and half 1, summary, history, distances, the final model (`runs/dev_quick/` by default; about 2 minutes). `verify_ensemble.py`: the same for step (d)'s ensemble, one level of the nesting at a time (`pixi run -e cuda python manual_zone/scratch/verify_ensemble.py runs/cnn_patch`): every start's files and seed; each start's pixels, halves and labels, no test pixel; each fold's scaler against that fold's training pixels; the early-stopping rule and the best epoch's weights; half-2 metrics recomputed; the starts differ, and start 1 beside the grid search; one fold's models per repeat reloaded from their weights and their fold's scaler, reproducing the saved predictions; each fold's average and the test probability (mean and sd over every model). Prints "ok" or "FAILED" per check (5-10 minutes)
9. `verify_blocks.py`: spatial cross-validation with the package's `data/blocks.py`: blocks, test blocks and folds with maps, distance to the nearest training pixel, block sizes of 50, 100 and 200 km compared, and `test_fraction` 0.1 against 0.2 over shifted block grids (about 2 minutes)
10. `figures_folds.py`: the folds at 200 km as figures, in `runs/scratch_fold_figures/`: where one round's pixels go (test, validation, training kept and dropped by balancing) for `test_fraction` 0.1 and 0.2 with 5 or 4 folds; a map of every round; one round on a block grid shifted 100 km (under a minute)
11. `time_cnn_epoch.py`: one CNN epoch on this machine's device (`cnn_patch.yaml`, repeat 1, fold 1, trained for 1 epoch and then 2: one epoch, the fixed cost per training, an estimate for the whole grid, peak memory). For choosing where `cnn_patch` runs; written for hansenws2's GPU (`pixi run -e cuda python manual_zone/scratch/time_cnn_epoch.py`), not run yet (about 5 minutes on the laptop CPU)

12. The U-Net (NOTES 2026-12-22 and 2026-12-23; in the package: `models/unet.py`, `TileDataset`, `MaskedBCEWithLogitsLoss`, `configs/experiments/unet.yaml`): `reprex_unet_tiles.py` (tiles by hand on a made-up 12 x 16 grid: cutting them, the loss mask, stitching predictions back; a second); `reprex_unet_layers.py` (pooling, bilinear upsampling by hand, the skip, the whole U-Net's shapes and weights, how far one output sees, a masked label never moving the weights; a few seconds); `prototype_unet_folds.py` (a self-contained U-Net on repeat 1's four folds of the real data, variants of the plan's settings, into `runs/scratch_unet/`; about 35 minutes on hansenws2's GPU, resumes); `summarise_unet_prototype.py` (it beside the MLP and the CNN on the same folds); `distance_curves_ensembles.py` (ROC AUC by distance to training for the ensembles and the prototype, with a figure); `check_unet_package.py` (the package's U-Net on the prototype's folds beside the prototype, and three ways to balance it, into `runs/scratch_unet_package/`; about 30 minutes on the GPU, resumes; `... check_unet_package.py summary` prints the comparison alone)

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
