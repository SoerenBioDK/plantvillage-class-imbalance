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

## Folders and files

| Folder or file | Content |
|---|---|
| `src/` | The main notebook and the modules |
| `runs/` | Results for the full training set and the reduced-data baselines: one `<experiment>.json` per experiment (per seed: training history, validation metrics, per-class report, confusion matrix, predictions), `_test.json` files with the test results, `experiment_log.csv`, and the background, saliency and corner-classifier results. `background_test_*.json` is an earlier background test (leaf only and background only), not used in the report |
| `frac_f10/`, `frac_f05/`, `frac_f02/` | E1a, E1b and E1c trained on 10, 5 and 2 percent of the training data: results in `runs/` and the notebook as run in `src/` |
| `figures/` | Report figures 1 to 5 (PDF and PNG) |
| `splits.json`, `split_groups_v4.csv` | Final leaf-grouped split and the leaf group of each image |
| `splits_v1.json`, `splits_v2_dedup.json`, `splits_v3_b64.json`, `split_groups_v3.csv` | Earlier splits, used by E0 and E0g |
| `random_split.ipynb` | Unzips the data and makes the first random split (used for E0) |
