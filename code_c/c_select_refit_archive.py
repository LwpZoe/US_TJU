"""Audit C five-fold results, select one configuration, refit trainval, archive.

This program never reads test_split.csv and never evaluates the independent test.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from configs import load_config
from data import MultiTaskDataset, MultiTaskUniformSampler
from losses import build_all_losses
from models import build_model
from train import build_optimizer, build_scheduler, train_epoch
from utils import multi_task_collate_fn, set_seed


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT.parent / 'dataset' / 'splits_trainval_test_seed2026_v3'
KEYS = (
    'c0_swin_fpn', 'c1_segcls_lite', 'c2_clsseg_rs0005', 'c2_clsseg_rs01',
    'c3_bidirectional', 'c3_detach', 'c3_detach_seg005', 'c3_balanced',
)
AUDIT = ROOT / 'outputs' / 'c_fivefold_audit'
PYTHON = '/root/miniconda3/envs/ultrasound/bin/python'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def split_audit():
    manifest_path = SPLITS / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert (manifest['trainval_rows'], manifest['test_rows'], manifest['tasks'], manifest['leakage_rows']) == (32310, 8078, 27, 0)
    expected = manifest['sha256']['outputs']
    paths = ['trainval_split.csv'] + [f'fold_{i}_{part}.csv' for i in range(1, 6) for part in ('train', 'val')]
    hashes = {}
    for name in paths:
        actual = sha256(SPLITS / name)
        assert actual == expected[name], (name, actual, expected[name])
        hashes[name] = actual
    full = pd.read_csv(SPLITS / 'trainval_split.csv')
    assert len(full) == 32310 and full['task_id'].nunique() == 27
    for fold in range(1, 6):
        train = pd.read_csv(SPLITS / f'fold_{fold}_train.csv')
        val = pd.read_csv(SPLITS / f'fold_{fold}_val.csv')
        assert len(train) + len(val) == len(full)
        assert train['task_id'].nunique() == val['task_id'].nunique() == 27
        assert not (set(train['group_key']) & set(val['group_key'])), f'fold {fold} group leakage'
    return {'manifest_sha256': sha256(manifest_path), 'split_sha256': hashes,
            'trainval_rows': len(full), 'tasks': full['task_id'].nunique()}


def fold_audit():
    rows, task_frames, files = [], [], []
    for key in KEYS:
        cfg_path = ROOT / 'configs' / f'config_v3_cv_{key}.yaml'
        cfg = load_config(str(cfg_path))
        assert cfg.seed == 2027 and cfg.get('validation.metric_for_best') == 'mean_score'
        assert Path(cfg.get('data.split_dir')).resolve() == SPLITS.resolve()
        for fold in range(1, 6):
            candidates = sorted((ROOT / cfg.output_dir / f'fold_{fold}').glob('*/final_summary.json'))
            assert len(candidates) == 1, (key, fold, 'expected exactly one completed run', candidates)
            run = candidates[0].parent
            subprocess.run([PYTHON, 'validate_c_fold_result.py', str(run), '--fold', str(fold)],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            summary = json.loads(candidates[0].read_text(encoding='utf-8'))
            score = float(summary['best_validation_score'])
            assert math.isfinite(score) and 0 <= score <= 1, (key, fold, score)
            frame = pd.read_csv(run / 'final_validation_metrics.csv')
            frame.insert(0, 'fold', fold)
            frame.insert(0, 'config', key)
            task_frames.append(frame)
            row = {'config': key, 'fold': fold, 'score': score,
                   'best_epoch': int(summary['best_epoch']),
                   'epochs_run': int(summary['total_epochs']),
                   'train_seconds': float(summary['total_train_time']),
                   'inference_seconds': float(summary['total_inference_time']),
                   'params': int(summary['model_params_total']),
                   'run_dir': str(run.relative_to(ROOT)),
                   'summary_sha256': sha256(candidates[0]),
                   'metrics_sha256': sha256(run / 'final_validation_metrics.csv'),
                   'config_sha256': sha256(run / 'config.yaml'),
                   'best_model_sha256': sha256(run / 'best_model.pth')}
            rows.append(row)
            files.extend([candidates[0], run / 'final_validation_metrics.csv', run / 'config.yaml'])
    assert len(rows) == 40 and len(task_frames) == 40
    raw = pd.DataFrame(rows).sort_values(['config', 'fold'])
    tasks = pd.concat(task_frames, ignore_index=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    raw.to_csv(AUDIT / 'c_fold_raw.csv', index=False)
    tasks.to_csv(AUDIT / 'c_task_metrics_raw.csv', index=False)
    numeric = [x for x in ('AUC', 'F1', 'MCC', 'DSC', 'ASD', 'HD', 'IoU', 'mAP', 'AP50', 'MRE', 'MAE', 'SDR@5px', 'SDR@10px') if x in tasks]
    tasks.groupby(['config', 'Task ID', 'Task Name'])[numeric].agg(['mean', 'std']).to_csv(AUDIT / 'c_task_mean_sd.csv')
    group = tasks.groupby(['config', 'fold', 'Task Name'])[numeric].mean(numeric_only=True).reset_index()
    group.to_csv(AUDIT / 'c_group_fold_raw.csv', index=False)
    group.groupby(['config', 'Task Name'])[numeric].agg(['mean', 'std']).to_csv(AUDIT / 'c_group_mean_sd.csv')
    ranked = raw.groupby('config').agg(score_mean=('score', 'mean'), score_sd=('score', 'std'),
                                       score_min=('score', 'min'), score_max=('score', 'max'),
                                       best_epoch_median=('best_epoch', 'median'),
                                       train_hours=('train_seconds', lambda s: s.sum() / 3600),
                                       params=('params', 'first')).reset_index()
    ranked = ranked.sort_values(['score_mean', 'score_sd', 'config'], ascending=[False, True, True])
    ranked.to_csv(AUDIT / 'c_config_ranking.csv', index=False)
    return raw, ranked, files


def make_selection(raw, ranked, split_info):
    selected = str(ranked.iloc[0]['config'])
    epochs = int(statistics.median_low(raw.loc[raw['config'] == selected, 'best_epoch'].tolist()))
    assert 1 <= epochs <= 100
    cfg_path = ROOT / 'configs' / f'config_v3_cv_{selected}.yaml'
    output = ROOT / 'outputs' / f'c_best_{selected}_trainval_refit_seed2027_epoch{epochs}'
    selection = {
        'status': 'LOCKED_BEFORE_REFIT_AND_TEST', 'time_utc': datetime.now(timezone.utc).isoformat(),
        'decision_rule': 'highest five-fold mean best_validation_score; lower sample SD, then config name break exact ties',
        'selected_config': selected, 'ranking': ranked.to_dict(orient='records'),
        'selected_fold_best_epochs': raw.loc[raw['config'] == selected].sort_values('fold')['best_epoch'].tolist(),
        'refit_epochs': epochs, 'refit_epoch_rule': 'lower median of five best_epoch values',
        'config_path': str(cfg_path.relative_to(ROOT)), 'config_sha256': sha256(cfg_path),
        'refit_output': str(output.relative_to(ROOT)), 'train_seed': 2027,
        'scheduler_rule': 'unchanged original configuration; only num_epochs changes',
        'initialization': 'fresh model from original ImageNet pretrained weights; no fold checkpoint loaded',
        'split_audit': split_info, 'test_evaluated': False,
    }
    path = AUDIT / 'selection_manifest.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        for field in ('selected_config', 'refit_epochs', 'config_sha256', 'refit_output'):
            assert old[field] == selection[field], (field, old[field], selection[field])
        return old
    assert not output.exists(), f'Untracked refit output already exists: {output}'
    dump_json(path, selection)
    return selection


def make_train_loader(config):
    df = pd.read_csv(SPLITS / 'trainval_split.csv')
    assert len(df) == 32310 and df['task_id'].nunique() == 27
    configs = (df[['task_id', 'task_name', 'num_classes']].drop_duplicates('task_id')
               .rename(columns={'task_id': 'task_id', 'task_name': 'task_name'}))
    config.set_task_configs_from_dataset([{'task_id': row.task_id, 'task_name': row.task_name,
                                          'num_classes': int(row.num_classes)} for row in configs.itertuples()])
    aug = config.get_augmentation_config('train')
    transforms = A.Compose([
        A.Resize(config.image_size, config.image_size),
        A.RandomBrightnessContrast(p=aug.get('random_brightness_contrast', 0.2)),
        A.GaussNoise(p=aug.get('gauss_noise', 0.1)),
        A.Normalize(mean=config.get('data.augmentation.normalize.mean'),
                    std=config.get('data.augmentation.normalize.std')),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'], clip=True, min_visibility=0.1),
       keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
    dataset = MultiTaskDataset(data_root=config.data_root, transforms=transforms, dataframe=df)
    sampler = MultiTaskUniformSampler(dataset=dataset, batch_size=config.batch_size,
                                      steps_per_epoch=config.get('training.steps_per_epoch'), seed=config.seed,
                                      type_weights=config.get('data.task_type_sampling_weights'))
    def worker_init(worker_id):
        import random
        random.seed(config.seed + worker_id)
        np.random.seed(config.seed + worker_id)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=config.num_workers,
                        pin_memory=config.get('data.pin_memory', True),
                        collate_fn=multi_task_collate_fn, worker_init_fn=worker_init)
    return loader


def refit(selection):
    out = ROOT / selection['refit_output']
    final_path = out / 'final_model.pth'
    if final_path.exists():
        return out
    assert not out.exists(), f'Partial refit exists; inspect before restart: {out}'
    assert sha256(ROOT / selection['config_path']) == selection['config_sha256']
    config = load_config(str(ROOT / selection['config_path']))
    config.config['experiment']['name'] = f"c_best_{selection['selected_config']}_trainval_refit_seed2027_epoch{selection['refit_epochs']}"
    config.config['experiment']['output_dir'] = str(out)
    config.config['experiment']['save_checkpoints'] = False
    config.config['data']['split_dir'] = str(SPLITS)
    config.config['data']['train_split_file'] = 'trainval_split.csv'
    config.config['data']['val_split_file'] = None
    config.config['training']['num_epochs'] = selection['refit_epochs']
    config.config['training']['early_stopping']['enabled'] = False
    config.config['validation']['enabled'] = False
    assert config.get('training.scheduler.type') == 'CosineAnnealingLR'
    config._set_attributes()
    assert config.device.type == 'cuda', 'GPU required for C refit'
    set_seed(config.seed)
    out.mkdir(parents=True)
    loader = make_train_loader(config)
    config.save(out / 'config.yaml')
    # Exercise the exact trainval data path and backward pass, then discard this
    # model and reset the seed so the real refit starts from fresh pretraining.
    smoke_model = build_model(config).to(config.device)
    smoke_losses, smoke_weights = build_all_losses(config)
    if isinstance(smoke_weights, torch.nn.Module):
        smoke_weights = smoke_weights.to(config.device)
    smoke_optimizer = build_optimizer(smoke_model, config, loss_weighter=smoke_weights)
    train_epoch(smoke_model, [next(iter(loader))], smoke_losses, smoke_weights,
                smoke_optimizer, config.device, config, current_epoch=0)
    del smoke_model, smoke_losses, smoke_weights, smoke_optimizer
    torch.cuda.empty_cache()
    set_seed(config.seed)
    loader = make_train_loader(config)
    print('C_REFIT_TRAINVAL_SINGLE_BATCH_PASS', flush=True)
    model = build_model(config).to(config.device)
    params = sum(p.numel() for p in model.parameters())
    losses, loss_weights = build_all_losses(config)
    if isinstance(loss_weights, torch.nn.Module):
        loss_weights = loss_weights.to(config.device)
    optimizer = build_optimizer(model, config, loss_weighter=loss_weights)
    scheduler = build_scheduler(optimizer, config)
    records = []
    for epoch in range(config.num_epochs):
        start = time.time()
        result = train_epoch(model, loader, losses, loss_weights, optimizer,
                             config.device, config, current_epoch=epoch)
        epoch_losses = result[0]
        lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            scheduler.step()
        record = {'epoch': epoch + 1, 'seconds': time.time() - start, 'lr': lr,
                  'mean_train_loss': float(np.mean([v for values in epoch_losses.values() for v in values])),
                  'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated()}
        records.append(record)
        with (out / 'train_history.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        print(f"REFIT_EPOCH {epoch+1}/{config.num_epochs} loss={record['mean_train_loss']:.6f} seconds={record['seconds']:.1f}", flush=True)
    tmp = out / 'final_model.pth.tmp'
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, final_path)
    dump_json(out / 'refit_manifest.json', {
        'selected_config': selection['selected_config'], 'epochs': config.num_epochs,
        'trainval_rows': 32310, 'seed': config.seed, 'params': params,
        'final_model_sha256': sha256(final_path), 'selection_manifest_sha256': sha256(AUDIT / 'selection_manifest.json'),
        'train_history_sha256': sha256(out / 'train_history.csv'),
        'test_evaluated': False,
    })
    return out


def verify_and_archive(selection, raw, files, out):
    model_path = out / 'final_model.pth'
    meta = json.loads((out / 'refit_manifest.json').read_text(encoding='utf-8'))
    assert sha256(model_path) == meta['final_model_sha256']
    assert sha256(out / 'train_history.csv') == meta['train_history_sha256']
    assert len(pd.read_csv(out / 'train_history.csv')) == selection['refit_epochs']
    config = load_config(str(out / 'config.yaml'))
    df = pd.read_csv(SPLITS / 'trainval_split.csv')
    config.set_task_configs_from_dataset([{'task_id': r.task_id, 'task_name': r.task_name,
                                          'num_classes': int(r.num_classes)} for r in df[['task_id', 'task_name', 'num_classes']].drop_duplicates('task_id').itertuples()])
    model = build_model(config)
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in model.parameters()) == meta['params']
    dump_json(out / 'postrun_verification.json', {
        'status': 'PASS', 'strict_weight_load': True, 'model_sha256': meta['final_model_sha256'],
        'selection_manifest_sha256': meta['selection_manifest_sha256'],
        'epochs': meta['epochs'], 'trainval_rows': meta['trainval_rows'], 'test_evaluated': False,
        'time_utc': datetime.now(timezone.utc).isoformat(),
    })
    (AUDIT / 'paper_note.txt').write_text(
        f"C-series eight-config single-seed five-fold validation: 40/40 folds. "
        f"Best C configuration: {selection['selected_config']}; mean validation score "
        f"{next(x['score_mean'] for x in selection['ranking'] if x['config'] == selection['selected_config']):.6f}. "
        f"Full trainval refit: {selection['refit_epochs']} epochs from pretrained initialization, "
        f"no early stopping or fold checkpoint. Independent test has not been evaluated.\n",
        encoding='utf-8')
    archive_dir = ROOT / 'outputs' / 'c_final_archive'
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / 'c_fivefold_best_trainval_refit.tar'
    if not archive.exists():
        selected_fold_weights = [ROOT / run / 'best_model.pth'
                                 for run in raw.loc[raw['config'] == selection['selected_config'], 'run_dir']]
        assert len(selected_fold_weights) == 5 and all(path.is_file() for path in selected_fold_weights)
        with tarfile.open(archive.with_suffix('.tar.tmp'), 'w') as tar:
            log_paths = [ROOT / 'run_logs' / 'c_44977_fold1_then_remaining_20261208.log',
                         ROOT / 'run_logs' / 'c_postrun_20261212.log']
            for path in sorted(set(files + selected_fold_weights + list(AUDIT.glob('*')) + list(out.glob('*')) + log_paths)):
                if path.is_file():
                    tar.add(path, arcname=str(path.relative_to(ROOT)))
        os.replace(archive.with_suffix('.tar.tmp'), archive)
    dump_json(archive_dir / 'archive_manifest.json', {
        'status': 'PASS', 'archive': str(archive.relative_to(ROOT)),
        'archive_sha256': sha256(archive), 'archive_bytes': archive.stat().st_size,
        'final_model_sha256': meta['final_model_sha256'], 'test_evaluated': False,
    })
    print('C_POSTRUN_COMPLETE', archive, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true', help='Check imports, split, and present fold status only')
    args = parser.parse_args()
    split_info = split_audit()
    if args.preflight:
        counts = {}
        for key in KEYS:
            cfg = load_config(str(ROOT / 'configs' / f'config_v3_cv_{key}.yaml'))
            counts[key] = len(list((ROOT / cfg.output_dir).glob('fold_*/*/final_summary.json')))
        print(json.dumps({'split_audit': split_info, 'completed_folds': counts}, indent=2))
        return
    raw, ranked, files = fold_audit()
    selection = make_selection(raw, ranked, split_info)
    print('C_SELECTION_LOCKED', selection['selected_config'], selection['refit_epochs'], flush=True)
    out = refit(selection)
    verify_and_archive(selection, raw, files, out)


if __name__ == '__main__':
    main()
