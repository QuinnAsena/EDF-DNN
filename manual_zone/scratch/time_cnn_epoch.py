"""How long does one CNN epoch take on this machine? For choosing where cnn_patch runs.

Trains cnn_patch.yaml's PatchCNN on repeat 1, fold 1 of the real data through
run.py's own functions, twice: for 1 epoch, then for 2. The difference is one
epoch on its own; the rest of the first time is the fixed cost of a training
(building the loaders, predicting the whole validation fold at the end, the
GPU warming up). From those two numbers it estimates the whole grid.

Reference, the laptop CPU (2026-12-17 smoke test): 1.2 min per epoch at
patch 9, peak memory 8.4 GB.

One real-data job at a time: it loads the whole table (~9 GB). Don't run it
on the laptop while a grid is running.

Run it all at once (a few minutes on a GPU, about 5 on the laptop CPU) with:
    pixi run -e cuda python manual_zone/scratch/time_cnn_epoch.py   (GPU machine)
    pixi run python manual_zone/scratch/time_cnn_epoch.py           (CPU)
"""

import copy
import resource
import time

import torch

import edf_dnn.train.run as run

experiment_path = "configs/experiments/cnn_patch.yaml"
experiment, data = run.load_configs(experiment_path)

# ---------------------------------------------------------------------------
# 1. The machine: which device the config's `device: auto` picks here
# ---------------------------------------------------------------------------
device = run.choose_device(experiment["device"])
print(f"device: {device}", end="")
if device.type == "cuda":
    print(f" ({torch.cuda.get_device_name(0)})", end="")
print(f"; PyTorch uses {torch.get_num_threads()} CPU threads", flush=True)

# ---------------------------------------------------------------------------
# 2. The data, split exactly as in every run (repeat 1, fold 1)
# ---------------------------------------------------------------------------
started = time.perf_counter()        # like Sys.time() in R
historical_data = run.load_pixel_table(data)
pool, test, folds = run.make_splits(historical_data, data)
# A CNN cuts its windows from a grid of every pixel's predictors (never labels)
grid_pixels = historical_data[["cell_id", *data["variables"]]]
del historical_data
training, validation = run.fold_split(pool, folds, 1, 1, data)
print(f"data read and split in {(time.perf_counter() - started) / 60:.1f} min", flush=True)

# ---------------------------------------------------------------------------
# 3. Two short trainings with one setting of the grid
# ---------------------------------------------------------------------------
# Speed doesn't depend on the dropout, learning rate or weight decay values,
# only on the patch size and batch size, so any setting will do: the first.
setting = run.grid_settings(experiment)[0]
print("setting:", setting, flush=True)

minutes = {}
for n_epochs in [1, 2]:
    # A copy, so the config stays as read: only this script's trainings are short
    short_experiment = copy.deepcopy(experiment)
    short_experiment["training"]["max_epochs"] = n_epochs
    started = time.perf_counter()
    history, best_epoch, predictions = run.train_one_fold(training, validation, setting, short_experiment,
                                                          data, device, grid_pixels)
    # The predictions come back to the CPU as plain numbers, so the GPU has
    # finished its work by now: the clock is fair
    minutes[n_epochs] = (time.perf_counter() - started) / 60
    print(f"{n_epochs} epoch(s): {minutes[n_epochs]:.2f} min; half-1 ROC AUC "
          f"{history['stopping_half_roc_auc'].round(3).tolist()}", flush=True)

# ---------------------------------------------------------------------------
# 4. Per epoch, per training, the whole grid
# ---------------------------------------------------------------------------
per_epoch = minutes[2] - minutes[1]
fixed = minutes[1] - per_epoch
# ~20 epochs per training: in the comparison the CNN's best epoch was 3-8,
# and patience adds 10 more (NOTES 2026-12-04)
epochs_per_training = 20
per_training = fixed + epochs_per_training * per_epoch
n_trainings = len(run.grid_settings(experiment)) * data["n_folds"] * data["n_repeats"]
print(f"\none epoch: {per_epoch:.2f} min; fixed cost per training: {fixed:.2f} min")
print(f"one training (~{epochs_per_training} epochs): ~{per_training:.0f} min; "
      f"{n_trainings} trainings: ~{n_trainings * per_training / 60 / 24:.1f} days")

# Peak memory: ru_maxrss is in kilobytes on Linux
print(f"peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", end="")
if device.type == "cuda":
    print(f"; GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", end="")
print()
