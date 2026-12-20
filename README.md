# US_TJU
Task-conditioned cross-scale feature adaptation for multi-task ultrasound analysis.

## Training
Use the Linux environment in environment.yml (adjust the installation prefix for your machine). Supply the FMC-UIA dataset, grouped split CSV files and encoder initialization files separately. Update the data and pretrained paths in a training configuration to match your installation. Use the same split files across models.

Training code and configs/config_v3_cv_*.yaml are grouped under code0906B (five backbones), code_c (eight task-interaction variants) and code_e (six adapter variants). Run from the corresponding directory. Example for the proposed model:

    cd code_e
    python train.py --config configs/config_v3_cv_e3_taskscope_relu.yaml --all-folds
    python refit_trainval.py --config configs/config_v3_cv_e3_taskscope_relu.yaml --epochs 81 --output outputs/e3_full

The training seed is 2027. Each fold uses its own held-out validation partition. The reported E3 ReLU refit used 81 epochs, the median of the five selected epochs.

## Frozen test evaluation
From the repository root, supply the matching final state dictionary. The archived evaluator verifies configuration, code, schema and checkpoint hashes. For a new independent reproduction, lock its own checkpoint and configuration digests in a separate working copy of the manifest before opening the test set. Use the untouched locked config for the archived checkpoint.

    python evaluate_one.py --name E3_ReLU --code code_e --config code_e/configs/config_v3_cv_e3_taskscope_relu.yaml --weights /path/to/final_model.pth --task-schema task_schema_27.json --preflight

For the single test pass replace --preflight with --data-root /path/to/dataset --test-csv /path/to/test_split.csv --output /path/to/new_result_directory. B3 and C2 both used code_c for frozen inference, with b3_locked.yaml and c2_locked.yaml respectively. The original B-series training implementation is in code0906B.
