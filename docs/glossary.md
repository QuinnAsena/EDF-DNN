# Glossary

Machine-learning terms in plain words, with where they show up in this repo
and the nearest R or statistics idea. Add a row whenever a new term comes up.

## Data and samples

| Term | Plain meaning | In our code | R / stats analogy |
|---|---|---|---|
| Tensor | PyTorch's array: numbers in any number of dimensions, like a numpy array. It can live on a GPU, and remembers the calculations done on it, for the gradients | everything that goes into a model | `array()`, `matrix()` |
| Sample | One example the model learns from: a pixel (MLP) or a patch (CNN) | `data/batching.py` | one row of a data frame |
| Feature / predictor | One input variable, e.g. `tcc` | `variables:` in `configs/data.yaml` | covariate, explanatory variable |
| Label / target | The answer the model should predict | `burned01` | response variable `y` |
| Dataset | Object that answers "how many samples?" and "give me sample i". A ready-made one (`TensorDataset`) or our own class with the two methods `__len__` and `__getitem__` (`PatchDataset`) | `data/batching.py` | |
| `TensorDataset` | Ready-made Dataset that bundles matching tensors: sample i is row i of each | `table_to_tensors` | `cbind()`-ed columns of one table |
| DataLoader | Deals a Dataset out in mini-batches, one per step of a for loop | `batch_loader` | `for (rows in chunks) table[rows, ]` |
| Sampler (`RandomSampler`, `BatchSampler`) | Decides the order rows are visited in (random or as they are) and cuts it into batches | `batch_loader` | `sample()`, then `split()` |
| Batch / mini-batch | A handful of samples processed together before one weight update. Full-batch = all data at once, as in the old code | `batch_size` in experiment configs | |
| Epoch | One full pass through the training data. With batches of 4096 that is 28 weight updates on a downsampled training fold (110,866 pixels); in the old full-batch code it was 1 | `max_epochs` | one iteration over all rows |
| Class imbalance | Far more of one class than the other (here about 6 unburned per burned pixel) | | rare-event data |
| Downsampling | Drop majority-class samples from the training folds until classes are balanced | `downsample` in `data/splits.py`, on every training fold | `sample()` on the unburned rows |
| `pos_weight` | Alternative to downsampling: keep every sample, but count each burned pixel's error (unburned / burned) times more in the loss | not used: same AUC as downsampling in geocomp-2025 (NOTES.md) | `weights =` in `glm()` |
| Scaling / normalisation | Rescale each variable to a similar range (0-1, or mean 0 and sd 1) so no variable dominates just by its units | `data/normalise.py` | `scale()` |
| Min-max scaling | (x - min) / (max - min), with min and max from the training pixels, so those span 0-1. Squashed by extreme values: heavily skewed variables need a log first | `MinMaxScaler`, saved by `save_scaler` | `scales::rescale()` |
| Transformed variable | A variable replaced by a fixed formula of itself before scaling, because min-max scaling is linear and keeps a long tail: a few extreme pixels set the maximum and squeeze the rest into a corner of 0-1. A log spreads them out; asinh (inverse hyperbolic sine) does the same for a variable with negative values (log-like for large values of either sign, nearly linear near 0). Nothing is fitted, so nothing leaks from validation or test pixels. Trees (XGBoost, random forest) use only the order of values and don't need it | `TRANSFORMED_VARIABLES` in `data/grid.py`: `flowacc_log10`, `tpi_asinh` | `log10()`, `asinh()` before `scale()` |
| Pickle | Python's way of saving any object to a file and loading it back unchanged | `scaler.pkl` | `saveRDS()` / `readRDS()` |
| Parquet | A compressed, column-by-column table file that keeps column types; much smaller and faster than CSV for millions of rows | `cv_predictions.parquet` | `arrow::read_parquet()` |
| float32 / float64 | Single (about 7 digits) and double (about 16 digits) precision numbers. Networks compute in float32: half the memory, ample precision | `read_pixel_table` reads predictors as float32 (x/y stay float64: they need every digit to find their cell) | R numerics are always float64 |
| Cyclical (sine/cosine) encoding | A circular variable (direction, day of year) as two columns, its sine and cosine, so the ends of the circle meet: aspect 359 and 1 degrees end up close together instead of at opposite ends of the scale | `aspect_east`, `aspect_north` from `aspect_components` in `data/grid.py` | eastness and northness in ecology: `sin(aspect * pi / 180)`, `cos(...)` |
| Data leakage | Information from validation or test data getting into training (e.g. a scaler fitted on all data), which makes scores look better than they are. Every step that learns from data (scaling, choosing predictors) happens inside the folds, on the training part only (Hastie, Tibshirani & Friedman 2009, section 7.10.2, "The wrong and right way to do cross-validation") | why folds and scaling sit in `data/` | `recipes`: `prep()` on training, `bake()` on new data |

## Network building blocks

| Term | Plain meaning | In our code | R / stats analogy |
|---|---|---|---|
| Neuron (unit) | Takes a weighted sum of its inputs plus a bias, then applies an activation function | | one linear predictor |
| Layer, `nn.Linear` | A set of neurons. "Linear" or "fully connected": every input feeds every neuron | `hidden_layer`, `output_layer` in `models/mlp.py` | `X %*% W + b` |
| Hidden layer, `hidden_size` | Layers between input and output; `hidden_size` is the number of neurons in each | `hidden_size` | |
| Weights and biases (parameters) | The numbers the network learns | | regression coefficients |
| Activation function, ReLU | A bend applied after each layer. ReLU = max(0, x). Without it, stacked layers collapse into one linear model | `nn.ReLU` in `models/mlp.py` | `pmax(0, x)` |
| MLP (multilayer perceptron) | Stacked linear layers with activations between them. An MLP with no hidden layer is logistic regression | `models/mlp.py` | `glm(family = binomial)` plus learned non-linear transforms of the predictors |
| Logit | The raw model output, from minus to plus infinity: the log-odds. Our models end without a sigmoid because `BCEWithLogitsLoss` applies it inside the loss (numerically safer); a model with its own sigmoid would have it applied twice | every model returns logits (a comment on each `return`) | `predict(type = "link")` |
| Sigmoid | Turns a logit into a probability between 0 and 1 | `predict_probabilities` | `plogis()` |
| Shape, `.squeeze(1)` | A tensor's size along each dimension. The model returns one logit per pixel as a one-column matrix, shape (batch, 1); `.squeeze(1)` drops that size-1 second dimension, giving shape (batch,) like the labels. The loss refuses mismatched shapes. A bare `.squeeze()` (old code) drops every size-1 dimension, including the batch dimension of a 1-pixel batch | `train/loop.py` | `dim()`; `m[, 1]` |
| Dropout | During training, randomly switch off a fraction of neurons on each pass, so the network can't rely on any single one. Reduces overfitting. Off at prediction time | `dropout` | |
| Bagging | Train many separate models on resamples of the data and average them. Dropout is often described as a cheap version of bagging many thinned networks inside one network | planned: the downsampling ensemble ("EasyEnsemble", TODO.md) | random forest = bagged trees |
| `model.train()` / `model.eval()` | Switch the model into training mode (dropout on) or evaluation mode (dropout off). Predicting switches to evaluation mode, so `train_one_epoch` switches back at the start of every epoch; without it, every epoch after the first would train with dropout off, with no error | `train/loop.py`; tested in `tests/test_loop.py` | |
| Forward hook (pre-hook) | A function PyTorch calls just before (pre-hook) or after every forward pass of a model, to look at its inputs or outputs without changing the model's code | `register_forward_pre_hook` in `tests/test_loop.py` (notes the mode of every batch) | `trace()` on a function |

## Training

| Term | Plain meaning | In our code | R / stats analogy |
|---|---|---|---|
| Loss function | One number measuring how wrong the predictions are; training makes it smaller | | negative log-likelihood |
| `BCEWithLogitsLoss` | Binary cross-entropy computed straight from logits (the sigmoid is applied inside, which is numerically safer) | created in `new_model` (`train/run.py`), passed to `fit` (`train/loop.py`) | binomial deviance / (2n) |
| Gradient | For each weight: which direction, and how strongly, to change it to reduce the loss | | partial derivatives |
| Backpropagation, `loss.backward()` | Computes the gradients for all weights at once, layer by layer, using the chain rule | `train/loop.py` | |
| `optimizer.zero_grad()` | Clears the previous gradients; PyTorch adds them up otherwise | `train/loop.py` | |
| Optimizer, Adam | Uses the gradients to update the weights (`optimizer.step()`). Adam adapts the step size for each weight (we use AdamW, which equals Adam when weight decay is 0; see Weight decay) | created in `new_model` (`train/run.py`); `optimizer.step()` in `train/loop.py` | `optim()`, but in many small steps on mini-batches |
| Learning rate | Size of each update step. Too big: training jumps around; too small: slow | `learning_rate` | step size |
| Gradient descent (SGD) | The basic update: weight - learning rate x gradient, for every weight, after every batch. Adam is a refinement of it | `manual_zone/scratch/reprex_cnn_learning.py` (one step by hand) | iteratively reweighted fitting, done in small steps |
| Weight initialisation (random start) | Weights start as small random numbers (PyTorch: uniform within +-1/sqrt(inputs)). Random, not all 0, so that kernels or neurons that start different can learn different things; identical starts would stay identical. The seed makes the draw repeatable | `reprex_cnn_learning.py` | starting values of an optimiser |
| Overfitting | The model memorises the training data and does worse on new data. Seen when validation loss rises while training loss keeps falling | | |
| Early stopping, patience | Stop when the validation score (here ROC AUC) hasn't improved for `patience` epochs, and go back to the best epoch's weights | `fit`, `patience` | |
| Hyperparameter | A setting we choose rather than the model learning it. Ours: hidden size (`hidden_size`), dropout, learning rate, batch size, the epoch cap (`max_epochs`), patience; for the CNN also the patch size (`patch_size`) and weight decay. The lists in a config are grid-searched; single values are fixed. Every model searches the same learning rates and dropouts, so none wins by being tuned more | `configs/experiments/` | tuning parameter |
| Grid search | Try every combination of hyperparameter values, each on every fold; the best mean validation ROC AUC wins | lists in experiment configs; `grid_settings` (sklearn `ParameterGrid`) and `cross_validate` in `train/run.py` | `expand.grid()` + a loop |
| Regularisation | Anything that stops a model fitting the training data too closely, so it does better on new data: dropout, weight decay, a smaller network or patch, a lower learning rate, early stopping, data augmentation (flipped or rotated patches) | dropout, `patience`, `weight_decay` (all in the configs); augmentation not yet | ridge or lasso penalties, `mgcv` smoothing penalties |
| Weight decay, AdamW | Shrinks every weight a little towards 0 at each update, so large weights must earn their place; the network version of ridge regression's L2 penalty. One number: bigger = stronger pull. AdamW is Adam with the decay applied to the weights directly (each step shrinks them by learning rate x weight decay), the recommended form for Adam; with weight decay 0 it is exactly Adam | `weight_decay` in a config's training section (searched in `cnn_patch.yaml`; 0 when not listed); `torch.optim.AdamW` in `new_model` | `glmnet(alpha = 0, lambda = )` |
| Seed | Fixed starting point for random numbers, so runs are reproducible. Reset before every model, so each setting and fold can be rerun on its own | `1984`; `torch.manual_seed` in `new_model` | `set.seed()` |
| Checkpoint, `state_dict` | The saved weights of a trained model (`.pt` file): every layer's numbers, by layer name. Loading them needs the same architecture and hidden size, built first, then `load_state_dict` | `runs/<experiment>/model.pt`, written by `train_final_model` | `saveRDS(coef(model))` |
| `torch.no_grad()` | Switches off gradient tracking when only predicting: faster, less memory | `train/loop.py` | |
| Device, GPU, CUDA | Where tensors and computations live. GPU = graphics card, much faster for networks; CUDA = NVIDIA's GPU platform | `device: auto`, `choose_device` | |

## Validation and evaluation

How the historical pixels are divided up (`make_splits` in `run.py`; whole
200 km blocks, stratified):

```
historical_data (all 1,311,645 pixels)
├── test (20%, whole blocks)    held out, scored once at the very end
└── pool (80%)                  split into 4 folds; 4 rounds, each fold validates once
    ├── training (3 folds)      learns the weights (downsampled to 50/50)
    └── validation (1 fold)     its blocks dealt into two halves:
        ├── half 1              early stopping (picks the epoch)
        └── half 2              the scores that choose the setting
```

The pool is dealt into folds and halves again on 3 shifted block grids
(repeats, `n_repeats`); the test set stays put. The chosen setting (best
mean over repeats x folds) retrains on the whole pool, for the median of
its best epochs (no validation fold is left to stop on), then scores once
on test (`train_final_model` in `run.py`).

| Term | Plain meaning | In our code | R / stats analogy |
|---|---|---|---|
| Training / validation / test set | Fit on training; pick hyperparameters and stop early on validation; report once on test (the held-out 20%, whole blocks). The validation scores helped make those choices, so they run slightly optimistic; the test score is the unbiased one (Hastie, Tibshirani & Friedman 2009, *The Elements of Statistical Learning*, section 7.2, https://doi.org/10.1007/978-0-387-84858-7). Careful: many ecology papers say "validation data" for what ML calls the test set | `hold_out_test_blocks` in `data/blocks.py`; `make_splits` in `train/run.py` (the random `hold_out_test`, `assign_folds` in `data/splits.py` remain for scratch scripts) | |
| Cross-validation, fold, k | Split the pool (every pixel not in the test set) into k folds. Each fold takes a turn as validation while the other k-1 train a fresh model, so every pool pixel validates exactly once. The final model then retrains on the whole pool | `n_folds` | `rsample::vfold_cv()`, `caret` |
| Stratified | Every fold (and the test set) keeps the same burned/unburned ratio | `data/splits.py` | `strata =` in `rsample` |
| Spatial block CV | Folds made of whole geographic blocks, so neighbouring pixels can't leak information across (Roberts et al. 2017). Here 200 km squares (the colleague's size), dealt into folds so that each fold gets a similar burned share ("stratified group k-fold": the blocks are the groups) | `assign_blocks`, `hold_out_test_blocks`, `assign_block_folds` in `data/blocks.py`; `block_size_km`; used by `make_splits` in `train/run.py` | `blockCV::cv_spatial()` |
| Validation halves (stopping half, scoring half) | Each validation fold's blocks are dealt into two halves. Early stopping watches half 1 (it picks the epoch); the reported validation scores come from half 2, which had no say in that pick. Picking the best of many epochs on the same pixels flatters the score (a winner's curse); the half-1 minus half-2 gap measures by how much, against the logistic regression's gap, which has no epoch to pick (NOTES 2026-12-17) | `STOPPING_HALF`, `SCORING_HALF`, `fold_split`, `train_one_fold` in `train/run.py`; `half` in `folds.parquet`; `stopping_half_roc_auc` in `cv_folds.csv` | a separate tuning and assessment set, like nested resampling |
| Buffer | Keeping validation or test pixels that sit right next to training pixels out of the score, since their near-copies in training flatter it. Usually done by dropping training pixels within d km of validation. Here on the validation side, so no training data are lost: every validation pixel is predicted and keeps its distance to training, so the score of the pixels at least d km away can be computed afterwards; d is not chosen yet, and selection uses every half-2 pixel. A softer version, considered for later: weight each pixel in the score by its distance instead of a cutoff (NOTES 2026-12-07) | `distance_km` in `folds.parquet` and `test_predictions.parquet` (from `distance_to_training_km` in `data/blocks.py`); no cutoff in selection yet | `blockCV::cv_buffer()`; `auc(label[distance >= d], probability[distance >= d])` |
| Nearest neighbour, KD-tree | The closest point in another set; a KD-tree is an index of point locations that makes this lookup fast | `distance_to_training_km` | `FNN::get.knnx()` |
| Repeated (spatial) cross-validation | Run the whole cross-validation again with a different split and average; shows how much the results depend on one arbitrary split (Schratz et al. 2019, https://doi.org/10.1016/j.ecolmodel.2019.06.002). Here each repeat shifts the block grid by a fraction of a block (0, 67, 133 km), giving new blocks, folds and halves; a new seed alone would give the same folds. The test set stays put. Repeat 1 is the plain blocked split | `n_repeats` in `data.yaml`; `offset_km` in `assign_blocks`; `make_splits` in `train/run.py`; `repeat` in `folds.parquet` and the cv_ files | `rsample::vfold_cv(repeats = )` |
| Threshold | Probability cut-off for calling a pixel burned. 0.5 for models trained on 50/50 data, where it matches the real burned share. Not a training setting: it only changes recall, precision, specificity and TSS (Liu et al. 2005, https://doi.org/10.1111/j.0906-7590.2005.03957.x) | `threshold` in `compute_metrics` | |
| Confusion matrix | Counts of true/false positives and negatives at a threshold | `train/metrics.py` | `table(observed, predicted)` |
| Accuracy | Share of all pixels classified correctly at a threshold: (TP + TN) / all. Misleading when one class dominates: on the test set, always saying "unburned" scores 82.4% with no skill at all, while FeedforwardTwo scores 74.9% at 0.5 (2026-12-18). Not computed here: recall, specificity and TSS say more | not computed | `mean(observed == predicted)`, `caret::confusionMatrix()` |
| Precision | Of the pixels predicted burned, the fraction that actually burned: TP / (TP + FP) | `train/metrics.py` | positive predictive value |
| Recall (sensitivity) | Of the pixels that actually burned, the fraction the model caught: TP / (TP + FN) | `train/metrics.py` | sensitivity |
| Specificity | Of the pixels that did not burn, the fraction correctly left out: TN / (TN + FP) | `train/metrics.py` | true negative rate |
| True skill statistic (TSS) | Recall + specificity - 1, at a threshold. 0 = random, 1 = perfect; unaffected by the burned share (Allouche et al. 2006) | `train/metrics.py` | Youden's J |
| Burned share (prevalence) | Fraction of the evaluated pixels that burned; the no-skill baseline for average precision and the Brier skill score | `train/metrics.py` | `mean(y)` |
| ROC AUC | Chance the model ranks a random burned pixel above a random unburned one. 0.5 = coin toss, 1 = perfect | `train/metrics.py` | `pROC::auc()` |
| ROC curve | Recall (true positive rate) against the false positive rate (1 - specificity) at every threshold; ROC AUC is the area under it. The diagonal is a coin toss | `report/figures.py` (`roc_figure`) | `pROC::roc()`, `plot(roc)` |
| Baseline | A simple model the network must beat to be worth it. Here logistic regression (a network with no hidden layer) on the same fold: validation ROC AUC 0.712 | `manual_zone/scratch/verify_training.py` | `glm(family = binomial)` |
| Ablation (ladder) | Find out what each part of a model contributes by comparing it with and without that part. As a ladder: add parts one at a time, and keep each only if it beats the step below by more than chance. That justifies the final design part by part | the CNN ladder (NOTES 2026-12-08) | nested models compared one term at a time: `drop1()`, `anova()` |
| Average precision (PR AUC) | Summary of the precision-recall curve; more informative when classes are imbalanced. A useless model scores the burned share (about 0.17 here) | `train/metrics.py` | `PRROC` |
| Precision-recall curve | Precision against recall at every threshold; average precision summarises it. A useless model sits at the burned share | `report/figures.py` (`precision_recall_figure`) | `PRROC::pr.curve()` |
| Brier score | Mean squared difference between predicted probability and the 0/1 outcome; lower is better (Brier 1950) | `train/metrics.py` | `mean((p - y)^2)` |
| Skill score | Any score S restated against a reference forecast: (S - S_reference) / (S_perfect - S_reference), which is 1 - S / S_reference when 0 is perfect (Brier, log loss). 1 = perfect, 0 = as good as the reference, below 0 = worse. Here the reference always predicts the burned share. Wheatcroft (2019, https://doi.org/10.1016/j.ijforecast.2018.11.010) warns that a perfect score is often out of reach, that the Brier and log-loss skill scores are biased, and that the ratio loses how two models compare; report the plain score beside it, as the report's Brier skill score tab does | `brier_skill_score` in `train/metrics.py` | R² = 1 - residual SS / total SS |
| Brier skill score | Brier score relative to always predicting the burned share. 1 = perfect, 0 = no skill, below 0 = worse than that. See Skill score | `train/metrics.py` | `1 - BS / BS_reference` |
| Log loss | Binary cross-entropy as an evaluation score: like Brier, but punishes confident mistakes much harder; lower is better | `train/metrics.py` | binomial deviance / (2n) |
| Calibration | Whether a predicted 0.7 really means about 70% of such pixels burn | | |
| Reliability diagram | Calibration as a plot: pixels binned by predicted probability, each bin's share that burned against its mean prediction. On the diagonal = well calibrated; below it = probabilities too high | `calibration_table` in `report/runs.py`, `report/figures.py` | `rms::val.prob()` |

## Spatial models (CNN, U-Net)

| Term | Plain meaning | In our code | R / stats analogy |
|---|---|---|---|
| Patch | A square window of pixels (channels x height x width, PyTorch's order) around a location; the input of the CNN. Ours are cut around every labelled pixel, and the label belongs to the centre pixel. The size is odd so the pixel sits in the middle, and a multiple of 3 for our CNNs (3, 9, 15, 21) | `patch_size`; `PatchDataset`; `manual_zone/scratch/reprex_patches.py` | `terra::focalValues(r, w = 15)`: every cell's window as a row |
| Shape order (N, C, H, W) | The order of an image tensor's dimensions. PyTorch: channels first, (C, H, W) for one patch and (N, C, H, W) for a batch of N. Many texts, TensorFlow and image files put channels last, (H, W, C): the same numbers, ordered differently. To convert, `.permute(2, 0, 1)` moves the dimensions; `.reshape` would scramble the values | `PatchDataset` gives (26, 15, 15); a batch (256, 26, 15, 15) | `terra::as.array(r)` is rows x columns x layers, (H, W, C) |
| `unfold` (sliding windows), view | `unfold` gives every window of a tensor along one dimension; done on rows then columns, every patch of the grid. It returns a view: a new way of reading the same memory, so nothing is copied until a batch is cut from it | `PatchDataset` | `terra::focalValues()`, but computed only for the cells asked for |
| Padding (of the grid) | Extra rows and columns of 0 around the whole grid, half a patch wide, so pixels on the edge get a full window too. Not the same as a convolution layer's own `padding` setting | `PatchDataset` | `terra::extend(r, 7, fill = 0)` |
| Valid channel (input mask) | An extra input channel: 1 where a cell has data, 0 where it doesn't (sea, outside the study area, padding). Missing cells are filled with 0, which after 0-1 scaling also means "lowest value"; the valid channel tells the two apart. It is what the network sees; what it is scored on is the loss mask | `table_to_grid` | `!is.na(r)` as an extra layer |
| Loss mask | Which pixels count in the loss: 1 = its error counts, 0 = ignored. A U-Net predicts every cell of a tile, so no-data cells (and, with spatial folds, labels held out for validation) must get 0 or they would add error. Often made from the same raster as the valid channel, but a different job: the input mask says what the network sees, the loss mask what it is scored on. The patch CNN needs none: its samples are data pixels only | planned: U-Net (loss per pixel with `reduction="none"`, times the mask, averaged over the mask) | prior weights of 0 or 1 in `glm(weights = )` |
| Channel | One layer of a stack. At the input, our variables (plus valid); after the first convolution, each channel is a learned feature map, a mix of all the input channels, not a variable | `Conv2d(90, 32, ...)`: 90 channels in, 32 out | one raster layer (input); a derived layer (after) |
| Convolution, kernel / filter | Slide a small window of learned weights across the map; each output pixel is a weighted sum of its neighbourhood | `models/cnn.py` | `terra::focal(r, w = matrix)`, with `w` learned |
| Weight sharing | A kernel uses the same weights at every position of the map, so a pattern means the same wherever it appears. 811 weights per kernel (90 channels x 3 x 3 + bias) instead of separate weights for every input number | `models/cnn.py` | one set of focal weights for the whole raster |
| Feature map | The output of a convolution: a derived raster the network learned to compute | | a derived layer |
| Pooling | Shrink a map by summarising each small window (e.g. its maximum): coarser detail, wider context. On each channel separately, with no weights. Multiplies the jump (see receptive field) by its stride: x3 for ours, x2 for the common 2 x 2 | `MaxPool2d(3, stride=3)` in `models/cnn.py`: 15 x 15 -> 5 x 5 | `terra::aggregate(r, fact = 3, fun = "max")`, layer by layer |
| Receptive field | The input cells that can influence one output value. Starts at 1 and grows at every layer: RF_new = RF_old + (kernel - 1) x jump, where the jump is how many input cells one step on the current map spans (the product of the strides so far). Not the kernel size, and not the patch size. "Can": with max pooling, for any one input only the winning cell's path counts | One cell after block 1: 3 x 3; after block 2's convolution: 5 x 5; after its pooling: 7 x 7, jump 3. The dense head (or global average) then sees the whole patch | nested `focal()` calls: a 3 x 3 focal of a 3 x 3 focal reaches 5 x 5 |
| Stride | How many cells a convolution or pooling window moves between positions: 1 = every cell, 2 = every other cell (halves the map) | `manual_zone/scratch/reprex_cnn_layers.py` | `terra::aggregate()` moves by `fact` cells |
| Padding (of a layer) | A ring of 0 a convolution layer adds around its own input, so the window can sit on edge cells; padding 1 with a 3 x 3 kernel keeps the map's size. Output size = (input + 2 x padding - kernel) // stride + 1 | `reprex_cnn_layers.py` | `terra::focal(..., fillvalue = 0)` |
| `nn.Sequential` | Chains layers: the output of each is the input of the next. Used for the CNN's blocks | `models/cnn.py` | a pipe, `\|>` |
| Flatten | Line up every value of every feature map into one long vector per sample, so a dense layer can take it. Keeps position: each cell gets its own weights | `models/cnn.py` | `as.vector()` |
| Global average pooling | Replace each feature map by its mean: one number per map. Few weights, but position is lost (the centre counts no more than a corner) | `CentreContextCNN` in `models/cnn.py` (rung 2 of the CNN ladder); `reprex_cnn_layers.py`, `reprex_centre_context.py` | `global(r, "mean")` per layer |
| Head | The last part of a network: it takes the features the earlier layers made and turns them into the output, here one logit. The part before it is the body (or backbone): in our CNNs, the two convolution blocks. Two models can share a body and differ only in the head, as rungs 2 and 3 do. Body and head are trained together, in one go | `self.head` in `models/cnn.py`; the CNNs' heads on `cnns.png` | `glm()` fitted on PCA scores: the PCA is the body, the `glm()` the head (but in a network both are learned together) |
| Dense layer, dense head | Dense = fully connected = `nn.Linear`: every input feeds every neuron, each link with its own weight (Keras calls the layer `Dense`). A dense head is a head made of dense layers; ours is Linear -> ReLU -> dropout -> Linear, the one-hidden-layer MLP (`FeedforwardSingle`). So an MLP is a dense head with no body: it works on the raw variables. Not every head is dense: the U-Net's is a 1 x 1 convolution, one logit per pixel | `self.head` in `PatchCNN` and `CentreContextCNN` | `X %*% W + b`, a ReLU, then the same again |
| Batch normalisation (`BatchNorm2d`) | After a convolution, rescale each feature map to mean 0 and sd 1 over the batch, then let the network learn its own scale and shift. Steadies training. In evaluation mode (`model.eval()`) it uses averages kept from training instead of the batch's own | `models/cnn.py` | `scale()` per layer, with learned rescaling |
| CNN (convolutional neural network) | Stacks of convolution and pooling layers, then a small fully connected head | `models/cnn.py` | |
| U-Net | Encoder (convolutions + pooling: shrinks the map, gains context) then decoder (upsampling back to full resolution); predicts every pixel of a tile at once | planned: `models/unet.py` | |
| Upsampling | The reverse of pooling: back to a finer resolution | planned: `models/unet.py` | `terra::disagg()` |
| Skip connection | Passes fine detail from the encoder straight to the decoder at the same resolution | planned: `models/unet.py` | |
