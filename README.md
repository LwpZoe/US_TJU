# US_TJU

Code for a compact task-conditioned model for 27 ultrasound analysis tasks, together with the backbone and mechanism ablations reported in our JBHI study.

## Contents

| Directory or file | Purpose |
| --- | --- |
| `code0906B/` | Five backbone configurations, training, and five-fold aggregation |
| `code_c/` | Eight task-interaction configurations, training, selection, and refitting |
| `code_e/` | Six cross-scale adaptation configurations, including E3 taskscope ReLU, training, and refitting |
| `evaluate_one.py` | Frozen final-checkpoint preflight and independent-test evaluation |
| `freeze_manifest.json`, `task_schema_27.json` | Checkpoint and code hashes, test-split hash, and task identity |
| `environment.yml` | Export of the Linux training environment |
| `SOURCE_AUDIT.md` | Source comparison with the archived training and evaluation implementations |

Run training commands from the corresponding code directory so its local `configs`, `data`, `models`, and `metrics` packages resolve correctly.

## Data and environment

Obtain the 27-task dataset from the [FMC-UIA challenge repository](https://github.com/lijiake2408/Foundation-Model-Challenge-for-Ultrasound-Image-Analysis). Images, annotations, grouped split CSV files, pretrained encoder weights, and model checkpoints are distributed separately. The published configurations retain their original absolute server paths. Set `data.root_path` and `data.split_dir` to the locations on your machine and provide the pretrained initialization required by the selected backbone.

The reported allocation has 40,388 task-associated rows. A grouped outer split assigned 32,310 rows to development and 8,078 to the independent test. Five group-disjoint folds partition the development pool. Split generation used seed 2026; all model training used one seed, 2027. The split directory must contain `fold_1_train.csv` through `fold_5_train.csv`, their corresponding `fold_N_val.csv` files, and `test_split.csv`. Exact numerical reproduction requires the same split files. The frozen test CSV SHA-256 is `e59cac2993adc354fe4cc9785d783709080b7964f93f2439eaeb62bc6a85591b`.

The data loader expects the released dataset paths and task columns, including `image_path`, `task_id`, and `task_name`. The `environment.yml` file is an exported environment snapshot containing a machine-specific `prefix` and package-mirror URLs; adapt these entries for your installation. Training used Python 3.10 and CUDA-enabled PyTorch.

## Training sequence

1. Run five-fold development on the fixed grouped folds. Select each fold checkpoint by its own validation score and retain all original fold values.
2. Compare configurations using the prespecified development score, four task families, fold variation, and abnormal failures. Lock the chosen structure and hyperparameters.
3. Take the median of the chosen configuration's five best epochs. Start a new model from its original pretrained initialization, train on all 32,310 development rows for the locked number of epochs, and use no validation early stopping or fold-best weights. The reported E3 taskscope ReLU refit used **81 epochs**.
4. Freeze the final checkpoint, preprocessing, task mapping, postprocessing, thresholds, and metric code. Evaluate the 8,078 independent-test rows once.

Example for the selected E3 taskscope ReLU configuration, after editing its YAML data paths:

```bash
cd code_e
python train.py --config configs/config_v3_cv_e3_taskscope_relu.yaml --all-folds
python refit_trainval.py \
  --config configs/config_v3_cv_e3_taskscope_relu.yaml \
  --epochs 81 \
  --output outputs/e3_taskscope_relu_full_trainval
```

Each series' `train.py` supports `--fold 1` through `--fold 5` and `--all-folds`. The five backbone configurations are under `code0906B/configs/config_v3_cv_b*.yaml`, the eight interaction configurations under `code_c/configs/config_v3_cv_c*.yaml`, and the six adaptation configurations under `code_e/configs/config_v3_cv_e*.yaml`. These filenames preserve the experimental identifiers; the paper names the variants by mechanism.

## Final checkpoints

The authors provided a [Baidu Netdisk folder named US_TJU_model](https://pan.baidu.com/s/1qEGhoOAjT2FPSN-6EHhw_w?pwd=xnvb), extraction code **xnvb**. Verify each downloaded file against the frozen SHA-256 below before loading it. The link was supplied by the authors; its current file inventory has not been independently verified.

| Model | Final trainval checkpoint SHA-256 |
| --- | --- |
| B3 Swin-T | `6345d77e25726abba7720378b8b6dfe21104abba88a56d09914bf7060742e559` |
| C2 task interaction | `fea27bb56f5212a348ecfd8dc82140ae31dde1ed885bc8bed4e59ca5b5ce9e87` |
| E3 taskscope ReLU | `2bacf84df89667c0612e7d373528707f69f43b35668c872abfc6a4ebc36e656f` |

The four-model internal comparison additionally used a DINOv3 Baseline checkpoint with SHA-256 `40b4033f9be9a4f566040840eb1e55d5c33d0b5e815ace116dca5ab3bdb0f421`. Its training implementation is outside the B/C/E release scope of this repository. On Linux, run `sha256sum /path/to/checkpoint.pth` to identify a downloaded checkpoint. Fold-best checkpoints and the original pretrained initialization serve different roles from the full-trainval checkpoints.

## Frozen evaluation

Run the evaluator from the repository root. For the archived E3 checkpoint, keep the original YAML unchanged because the evaluator checks its hash. Preflight checks checkpoint loading and the locked model, dataset, metric, configuration, and task-schema files.

```bash
python evaluate_one.py \
  --name E3_ReLU --code code_e \
  --config code_e/configs/config_v3_cv_e3_taskscope_relu.yaml \
  --weights /path/to/E3_final_model.pth \
  --task-schema task_schema_27.json --preflight
```

For a single test pass, replace `--preflight` with `--data-root /path/to/dataset --test-csv /path/to/splits/test_split.csv --output /path/to/new_output`. The output directory must not already exist. The evaluator writes `task_metrics.csv`, `classification_predictions.csv`, and `run_manifest.json`.

The B3 and C2 frozen evaluations use `--code code_c` with `--name B3 --config b3_locked.yaml` and `--name C2 --config c2_locked.yaml`, respectively. B-series development training uses `code0906B`. The metrics are DSC/ASD/HD for segmentation, AUC/F1/MCC for classification, IoU/mAP/AP50 for detection, and MRE/MAE/SDR for regression. Distances refer to the resized 256 × 256 image grid.

For a newly trained checkpoint, create and lock a separate evaluation manifest before evaluating a new test set. Editing the archived config or checkpoint causes the published frozen preflight to fail its hash check.

## Scope and rights

This repository publishes training and evaluation code. It omits patient data, annotations, split CSVs, outputs, and weights. The five-fold tables report held-out validation performance with one training seed; the final checkpoints underpin a separate single-pass independent-test evaluation. [SOURCE_AUDIT.md](SOURCE_AUDIT.md) records the source comparisons performed before this release.

See [LICENSE.md](LICENSE.md) for the rights notice and upstream attribution. The [official FMC-UIA baseline repository](https://github.com/lijiake2408/Foundation-Model-Challenge-for-Ultrasound-Image-Analysis) says that its baseline code is for competition use only. Dataset files, pretrained weights, and third-party software retain their respective source terms.
