# Predicting plant species and disease from leaf images (PlantVillage)

Code and results for the report on class-imbalance handling (weighted loss, focal loss,
oversampling) for a ResNet-18 on the Pepper, Potato and Tomato subset of PlantVillage (15 classes).
Deep Learning for Visual Recognition, Aarhus University, Group 27
(Søren Møller Jepsen and Magnus Spangsberg Pleshardt).

## Data

PlantVillage (Pepper, Potato and Tomato subset) from Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease

## Main code: `src/Experiments_v2.ipynb`

The main notebook. Every experiment, analysis, figure and the final test evaluation was run from
it, and it is saved with its output. It imports the modules in `src/` (table below). Its sections:

1. Setup, data loading and sanity checks
2. Data checks, leakage checks and the leaf-grouped split
3. Running an experiment and analysing the runs
4. Reduced training sets and the method comparison
5. Background swap, saliency and corner-classifier checks
6. Report figures
7. Final test evaluation

## Modules (`src/`)

| File | What to look at |
|---|---|
| `experiment.py` | `DEFAULTS` (seeds 0, 42, 123, 10 epochs, batch size 32, Adam with lr 1e-4, 224x224), `run_experiment` (training for all seeds, cosine learning rate, results saved to `runs/`), `final_test_eval` |
| `losses.py` | `get_loss_function`: plain cross-entropy, class-weighted cross-entropy with inverse-frequency weights (E1a), `FocalLoss` with gamma 2 and no alpha (E1b) |
| `dataset.py` | `get_transforms`: horizontal flip only, or stronger augmentation for E2; test-time transform is resize and normalise only. `build_dataloaders`: oversampling with a `WeightedRandomSampler` (E1c) |
| `models.py` | `get_resnet18`: ImageNet-pretrained ResNet-18 with a new 15-class head, all layers trained |
| `trainer.py` | Training loop (`fit`) and evaluation (`evaluate_full`: accuracy, macro-F1, per-class report, confusion matrix) |
| `sanity_checks.py` | Checks run before training: data statistics, split overlap and class order, initial loss close to ln(15), overfitting one batch, class-weight order |
| `experiment_log.py` | Writes one row per run to `runs/experiment_log.csv` |

## Report section to code and results

Cell names refer to the first comment line or heading of a cell in `src/Experiments_v2.ipynb`.

| Report | Notebook cells | Result files |
|---|---|---|
| Data, leakage check and leaf-grouped split (Methods 3.1) | "Duplicate-image check", the "Leakage check" cells, "Leaf-grouped split v4" (final split), "Split consistency", "Leaf-group check 1 and 2" | `splits.json` (final split), `split_groups_v4.csv`, `runs/leaf_group_nn_check.json`, `runs/group_check_montage.png` |
| Sanity checks | "1. Data loading and sanity checks" | printed output in the notebook |
| Baseline protocol: constant vs cosine learning rate, BatchNorm diagnosis (Results 4.1) | "BatchNorm diagnosis of the seed 123 collapse", "BatchNorm control", "BatchNorm recalibration on the E0ga checkpoints" | `runs/E0.json`, `E0g.json`, `E0g2.json`, `E0ga.json` and their `_curves.png` / `_confusion.png` |
| Full training set (Table 1, 100%) | "2. Run the experiment", "Pooled recall and precision per class", "E2 versus E0ga" | `runs/E0ga.json`, `E1a.json`, `E1b.json`, `E1c.json`, `E2.json` |
| Reduced training data (Table 1, Figures 2 and 3) | "Fraction splits", "Baseline (cosine lr) trained on 25, 10, 5 and 2 percent", "E1a, E1b and E1c trained on one data fraction", "Method comparison at one fraction" (Fisher tests) | `runs/E0f25.json` to `E0f02.json`, `frac_f10/runs/`, `frac_f05/runs/`, `frac_f02/runs/` |
| Re-training of oversampling at 2% | "Re-train E1c at 2%" | `frac_f02/runs/E1c_original.json`, `frac_f02/runs/experiment_log_before_retrain.csv` |
| Grad-CAM (Figure 4) | "Grad-CAM for one checkpoint" | `runs/E0ga_gradcam_seed0.png`, `runs/E0ga_gradcam_seed42.png` |
| Corner classifier | "Corner-patch classifier" | `runs/corner_patch_test.json` |
| Background swap (Figure 5, Table 3) | "Background swap and saliency checks" section | `runs/background_swap_E0ga.json`, `background_swap_E0ga_hull.json`, `background_swap_E2.json`, `background_swap_E2_hull.json` |
| Background swap on the 5% models | "Background swap (hull mask) for the 5% models" | `runs/background_swap_frac_f05_hull.json` |
| Saliency score and randomisation check | "Saliency scoring", "Saliency comparison", "Randomisation sanity check" | `runs/saliency_score_E0ga.json`, `saliency_score_E2.json`, `saliency_randomisation_E0ga.json` |
| Test set (Table 4) | "4. Final test evaluation" | `runs/*_test.json`, `frac_f*/runs/*_test.json` |
| Report figures 1 to 5 | "Report figures 1 to 5" | `figures/` |

## Experiment IDs

| ID | Meaning |
|---|---|
| E0 | First baseline on the random split (leaky, reference only) |
| E0g | Baseline on the first leaf-grouped split (`splits_v3_b64.json`), reference only |
| E0g2 | Baseline on the final split (`splits.json`), constant learning rate |
| E0ga | Final baseline: final split, cosine learning rate. All later experiments are compared with it |
| E1a / E1b / E1c | Weighted loss / focal loss / oversampling |
| E2 | Stronger augmentation (random crop, rotation, colour jitter) |
| E0f25, E0f10, E0f05, E0f02 | Baseline on 25, 10, 5 and 2 percent of the training data |
## Result files

Each `<experiment>.json` holds, per seed, the training history and the validation accuracy,
macro-F1, per-class report, confusion matrix and predictions. Files ending in `_test.json` hold
the test-set evaluation. `experiment_log.csv` has one row per run.

## Other files

| File or folder | Content |
|---|---|
| `random_split.ipynb` | Unzips the data and makes the first random split (used for E0) |
| `frac_f*/src/Experiments_v2.ipynb` | Copy of the main notebook as run for that data fraction |
| `runs/background_test_E0ga.json`, `runs/background_test_E2.json` | Earlier background test (leaf only and background only), not used in the report |
| `splits_v1.json`, `splits_v2_dedup.json`, `splits_v3_b64.json`, `split_groups_v3*.csv` | Earlier splits, kept for traceability. `splits.json` is the final one |
