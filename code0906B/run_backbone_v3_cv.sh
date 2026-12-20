#!/usr/bin/env bash
set -euo pipefail

BACKBONE=${1:?Usage: bash run_backbone_v3_cv.sh b1|b2|b3|b4|b5 fold1|all}
MODE=${2:?Usage: bash run_backbone_v3_cv.sh b1|b2|b3|b4|b5 fold1|all}
ROOT=/root/autodl-tmp/Foundation-Model-Challenge-for-Ultrasound-Image-Analysis-main
cd "$ROOT/code0906B"

case "$BACKBONE" in
  b1) CONFIG=configs/config_v3_cv_b1_resnet18.yaml; CACHE=/root/.cache/huggingface/hub ;;
  b2) CONFIG=configs/config_v3_cv_b2_resnet50.yaml; CACHE=/root/.cache/huggingface/hub ;;
  b3) CONFIG=configs/config_v3_cv_b3_swin_t.yaml; CACHE=/root/hf_cache_swin/hub ;;
  b4) CONFIG=configs/config_v3_cv_b4_efficientnet_b0.yaml; CACHE=/root/hf_cache_effb0/hub ;;
  b5) CONFIG=configs/config_v3_cv_b5_mobilenetv3_large.yaml; CACHE=/root/hf_cache_mnv3/hub ;;
  *) echo "Unknown backbone: $BACKBONE" >&2; exit 2 ;;
esac
case "$MODE" in
  fold1) FOLD_ARGS=(--fold 1) ;;
  all) FOLD_ARGS=(--all-folds) ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac

PY=/root/miniconda3/envs/ultrasound/bin/python
test -x "$PY"
test -f "$CONFIG"
test -d "$CACHE"
test -f "$ROOT/dataset/splits_trainval_test_seed2026_v3/split_manifest.json"
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q .; then
  echo 'No GPU is available; start this experiment after activating a GPU instance.' >&2
  exit 1
fi
if pgrep -af '[p]ython.*code0906B/train.py|[p]ython train.py' | grep -q .; then
  echo 'A training process is already running; inspect it before starting another.' >&2
  exit 1
fi
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$CACHE"
export OMP_NUM_THREADS=4
mkdir -p run_logs
LOG="run_logs/${BACKBONE}_${MODE}_seed2027_$(date +%Y%m%d_%H%M%S).log"
echo "Config: $CONFIG"
echo "Log: $ROOT/code0906B/$LOG"
"$PY" -u train.py --config "$CONFIG" "${FOLD_ARGS[@]}" 2>&1 | tee "$LOG"
