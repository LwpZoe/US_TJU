"""Fixed-epoch E-series refit on the complete v3 trainval pool; never opens test."""
import argparse
import hashlib
import json
import os
import random
import time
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
from losses.loss_functions import AdaptiveLossWeighter
from models import build_model
from train import build_optimizer, build_scheduler, train_epoch
from utils import multi_task_collate_fn, set_seed


def make_loader(config, split_path):
    df = pd.read_csv(split_path).reset_index(drop=True)
    if len(df) == 0 or df.task_id.nunique() != 27:
        raise ValueError(f"Expected all 27 tasks in trainval, got {df.task_id.nunique()}")
    tasks = df[['task_id', 'task_name', 'num_classes']].drop_duplicates('task_id')
    config.set_task_configs_from_dataset(tasks.to_dict('records'))
    aug = config.get_augmentation_config('train')
    transforms = A.Compose([
        A.Resize(config.image_size, config.image_size),
        A.RandomBrightnessContrast(p=aug.get('random_brightness_contrast', 0.2)),
        A.GaussNoise(p=aug.get('gauss_noise', 0.1)),
        A.Normalize(mean=config.get('data.augmentation.normalize.mean'),
                    std=config.get('data.augmentation.normalize.std')),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'],
                                clip=True, min_visibility=0.1),
       keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
    dataset = MultiTaskDataset(data_root=config.data_root, transforms=transforms, dataframe=df)
    sampler = MultiTaskUniformSampler(
        dataset=dataset, batch_size=config.batch_size,
        steps_per_epoch=config.get('training.steps_per_epoch'), seed=config.seed,
        type_weights=config.get('data.task_type_sampling_weights', None))
    def worker_init_fn(worker_id):
        random.seed(config.seed + worker_id)
        np.random.seed(config.seed + worker_id)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=config.num_workers,
                        pin_memory=config.get('data.pin_memory', True),
                        collate_fn=multi_task_collate_fn, worker_init_fn=worker_init_fn)
    return loader, len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--epochs', required=True, type=int)
    ap.add_argument('--output', required=True)
    ap.add_argument('--smoke', action='store_true', help='One real train batch, no saved model')
    args = ap.parse_args()
    if args.epochs <= 0:
        ap.error('--epochs must be positive')
    config = load_config(args.config)
    split = Path(config.data_root) / 'splits_trainval_test_seed2026_v3' / 'trainval_split.csv'
    if not split.is_file():
        raise FileNotFoundError(split)
    output = Path(args.output)
    if not args.smoke and output.exists():
        raise FileExistsError(f'Refit output already exists: {output}')
    config.config['experiment']['name'] += '_full_trainval_refit'
    config.exp_name = config.config['experiment']['name']
    config.config['experiment']['output_dir'] = str(output)
    config.output_dir = output
    config.config['training']['num_epochs'] = args.epochs
    config.num_epochs = args.epochs
    config.config['training']['early_stopping']['enabled'] = False
    if args.smoke:
        config.config['training']['steps_per_epoch'] = 1
    set_seed(config.seed)
    loader, count = make_loader(config, split)
    model = build_model(config).to(config.device)
    losses, weights = build_all_losses(config)
    if isinstance(weights, torch.nn.Module):
        weights = weights.to(config.device)
    optimizer = build_optimizer(model, config, loss_weighter=weights)
    scheduler = build_scheduler(optimizer, config)
    if args.smoke:
        train_epoch(model, loader, losses, weights, optimizer, config.device, config, current_epoch=0)
        print('SMOKE_PASS: one real trainval batch, forward and backward')
        return
    output.mkdir(parents=True)
    digest = hashlib.sha256(split.read_bytes()).hexdigest()
    manifest = {
        'config': args.config, 'seed': config.seed, 'epochs': args.epochs,
        'trainval_csv': str(split), 'trainval_sha256': digest,
        'trainval_samples': count, 'tasks': 27,
        'selection': 'median of five best_epoch values; no fold weights loaded',
        'early_stopping': False, 'validation': False, 'independent_test': False,
        'scheduler': config.config['training']['scheduler'],
    }
    (output / 'refit_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (output / 'config_snapshot.json').write_text(json.dumps(config.config, indent=2, default=str), encoding='utf-8')
    started = time.time()
    for epoch in range(args.epochs):
        print(f'EPOCH {epoch + 1}/{args.epochs}', flush=True)
        result = train_epoch(model, loader, losses, weights, optimizer, config.device, config, current_epoch=epoch)
        epoch_losses = result[0]
        mean_loss = float(np.mean([np.mean(v) for v in epoch_losses.values() if v]))
        print(f'EPOCH_DONE {epoch + 1}/{args.epochs} mean_task_loss={mean_loss:.6f}', flush=True)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                raise RuntimeError('ReduceLROnPlateau requires validation and cannot be used in full trainval refit')
            scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(), 'config': config.config},
                       output / 'latest_checkpoint.pth')
    final = output / 'final_model.pth'
    torch.save(model.state_dict(), final)
    manifest.update({'completed': True, 'elapsed_seconds': time.time() - started,
                     'final_weight_sha256': hashlib.sha256(final.read_bytes()).hexdigest()})
    (output / 'refit_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'REFIT_COMPLETE {final}', flush=True)


if __name__ == '__main__':
    main()
