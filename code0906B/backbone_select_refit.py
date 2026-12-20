"""Select a backbone on five validation folds and refit on full trainval."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import yaml

from configs import load_config
from losses import build_all_losses
from models import build_model
from train import build_dataloaders, build_optimizer, build_scheduler, train_epoch
from utils import set_seed

ROOT = Path(__file__).resolve().parent
SPLIT = ROOT.parent / "dataset" / "splits_trainval_test_seed2026_v3"
AUDIT = ROOT / "outputs" / "backbone_fivefold_audit" / "audit_report.json"
CHOICES = {
    "B1 ResNet-18": ("b1_resnet18_fpn_v3_cv_seed2027", "config_v3_cv_b1_resnet18.yaml"),
    "B2 ResNet-50": ("b2_resnet50_fpn_v3_cv_seed2027", "config_v3_cv_b2_resnet50.yaml"),
    "B3 Swin-T": ("b3_swin_t_fpn_v3_cv_seed2027", "config_v3_cv_b3_swin_t.yaml"),
    "B4 EfficientNet-B0": ("b4_efficientnet_b0_fpn_v3_cv_seed2027", "config_v3_cv_b4_efficientnet_b0.yaml"),
    "B5 MobileNetV3-Large": ("b5_mobilenetv3_large_fpn_v3_cv_seed2027", "config_v3_cv_b5_mobilenetv3_large.yaml"),
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def choose():
    assert json.loads(AUDIT.read_text())["status"] == "PASS"
    manifest = json.loads((SPLIT / "split_manifest.json").read_text())
    assert manifest["trainval_rows"] == 32310 and manifest["test_rows"] == 8078
    scores = []
    for label, (name, filename) in CHOICES.items():
        runs = []
        fold_metrics = []
        for fold in range(1, 6):
            paths = list((ROOT / "outputs" / name / f"fold_{fold}").glob("*/final_summary.json"))
            assert len(paths) == 1, (name, fold)
            runs.append(json.loads(paths[0].read_text()))
            with (paths[0].parent / "final_validation_metrics.csv").open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 27
            group_metrics = {}
            for group, key in (("classification", "AUC"), ("segmentation", "DSC"), ("detection", "IoU"), ("Regression", "MRE")):
                values = [float(row[key]) for row in rows if row["Task Name"] == group]
                assert values and all(math.isfinite(v) for v in values), (name, fold, group)
                group_metrics[group] = statistics.mean(values)
            fold_metrics.append(group_metrics)
        values = [float(run["best_validation_score"]) for run in runs]
        epochs = [int(run["best_epoch"]) for run in runs]
        assert all(math.isfinite(v) for v in values)
        flags = []
        for fold, item in enumerate(fold_metrics, 1):
            if item["detection"] < 0.4:
                flags.append(f"fold {fold}: detection IoU below 0.4")
            if item["classification"] < 0.5 or item["segmentation"] < 0.5:
                flags.append(f"fold {fold}: classification or segmentation below 0.5")
            if item["Regression"] > 20:
                flags.append(f"fold {fold}: regression MRE above 20 px")
        scores.append({"label": label, "output_name": name, "config_file": filename,
                       "fold_scores": values, "score_mean": statistics.mean(values),
                       "score_sample_sd": statistics.stdev(values), "best_epochs": epochs,
                       "refit_epochs": int(statistics.median(epochs)),
                       "fold_primary_metrics": fold_metrics,
                       "primary_metric_mean_sd": {group: {"mean": statistics.mean([x[group] for x in fold_metrics]), "sample_sd": statistics.stdev([x[group] for x in fold_metrics])} for group in ("classification", "segmentation", "detection", "Regression")},
                       "failure_flags": flags,
                       "trainable_parameters": int(runs[0]["model_params_trainable"])})
    # Predeclared criterion: mean of the common validation selection score.
    # Lower fold SD and parameter count are deterministic tie breakers only.
    winner = sorted(scores, key=lambda x: (-x["score_mean"], x["score_sample_sd"], x["trainable_parameters"]))[0]
    if winner["failure_flags"]:
        raise RuntimeError(f"Highest-scoring configuration has abnormal folds; manual review required: {winner['failure_flags']}")
    return scores, winner

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    scores, winner = choose()
    out = ROOT / "outputs" / (winner["output_name"] + "_trainval_refit")
    if out.exists():
        raise RuntimeError(f"Refit output already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    original = ROOT / "configs" / winner["config_file"]
    cfg = yaml.safe_load(original.read_text())
    cfg["experiment"]["name"] = winner["output_name"] + "_trainval_refit"
    cfg["experiment"]["output_dir"] = str(out)
    cfg["experiment"]["save_checkpoints"] = False
    cfg["data"]["train_split_file"] = "trainval_split.csv"
    # build_dataloaders constructs a validation loader; refit never iterates it.
    cfg["data"]["val_split_file"] = "trainval_split.csv"
    cfg["training"]["num_epochs"] = winner["refit_epochs"]
    # Keep the selected backbone's original learning-rate schedule unchanged.
    # Only the stopping epoch is fixed from cross-validation, since full
    # trainval has no validation subset for early stopping.
    cfg["training"].setdefault("early_stopping", {})["enabled"] = False
    cfg_path = out / "locked_refit_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    decision = {"status": "LOCKED", "criterion": "highest five-fold mean of common validation selection score; ties: lower sample SD, then fewer trainable parameters", "abnormal_fold_review": "All four primary task metrics and fold variation recorded; automatic refit pauses if the selected configuration crosses a predefined failure threshold.", "all_candidates": scores, "selected": winner, "original_config_sha256": digest(original), "trainval_csv_sha256": digest(SPLIT / "trainval_split.csv"), "test_csv_opened": False, "refit_config": str(cfg_path)}
    (out / "selection_manifest.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps({"selected": winner, "output": str(out)}, indent=2), flush=True)
    if args.plan_only:
        return

    cache = {"B1 ResNet-18": "/root/.cache/huggingface/hub", "B2 ResNet-50": "/root/.cache/huggingface/hub", "B3 Swin-T": "/root/hf_cache_swin/hub", "B4 EfficientNet-B0": "/root/hf_cache_effb0/hub", "B5 MobileNetV3-Large": "/root/hf_cache_mnv3/hub"}
    os.environ["HF_HUB_CACHE"] = cache[winner["label"]]
    config = load_config(str(cfg_path))
    set_seed(config.seed)
    train_loader, unused_val_loader = build_dataloaders(config)
    assert len(train_loader.dataset) == 32310
    del unused_val_loader
    model = build_model(config).to(config.device)
    losses, weights = build_all_losses(config)
    if isinstance(weights, torch.nn.Module):
        weights = weights.to(config.device)
    optimizer = build_optimizer(model, config, loss_weighter=weights)
    scheduler = build_scheduler(optimizer, config)
    started = time.time()
    for epoch in range(config.num_epochs):
        print(f"REFIT_EPOCH_START {epoch + 1}/{config.num_epochs}", flush=True)
        train_epoch(model, train_loader, losses, weights, optimizer, config.device, config, current_epoch=epoch)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                raise RuntimeError("Refit cannot use a validation-dependent scheduler")
            scheduler.step()
        print(f"REFIT_EPOCH_COMPLETE {epoch + 1}/{config.num_epochs} elapsed_h={(time.time()-started)/3600:.3f}", flush=True)
    final = out / f"final_model_epoch{config.num_epochs}.pth"
    torch.save(model.state_dict(), final)
    decision.update({"status": "COMPLETE", "final_model": str(final), "final_sha256": digest(final), "elapsed_hours": (time.time()-started)/3600})
    (out / "selection_manifest.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"TRAINVAL_REFIT_COMPLETE {final} {decision['final_sha256']}", flush=True)

if __name__ == "__main__":
    main()
