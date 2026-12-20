"""Run one frozen model on the independent test CSV after GPU preflight.

Run each model in a separate Python process with its own archived code directory.
The --preflight mode builds all 27 heads and strictly loads the final weights
without reading the test CSV.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


METRICS = {
    'classification': ('AUC', 'F1', 'MCC'),
    'segmentation': ('DSC', 'ASD', 'HD'),
    'detection': ('IoU', 'mAP', 'AP50'),
    'Regression': ('MRE', 'MAE', 'SDR@5px', 'SDR@10px'),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(args):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'freeze_manifest.json').read_text(encoding='utf-8'))
    entry = next((item for item in manifest['models'] if item['name'] == args.name), None)
    if entry is None:
        raise ValueError(f'Unknown frozen model: {args.name}')
    for label, path, expected in (
        ('weight', args.weights, entry['weight_sha256']),
        ('config', args.config, entry['config_sha256']),
        ('task schema', args.task_schema, manifest['task_schema_sha256']),
        ('model code', Path(args.code) / 'models' / 'multitask_model.py', entry['model_code_sha256']),
        ('dataset code', Path(args.code) / 'data' / 'dataset.py', entry['dataset_code_sha256']),
        ('metric code', Path(args.code) / 'metrics' / 'extended.py', entry['metric_code_sha256']),
    ):
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f'{label} SHA-256 mismatch: {actual} != {expected}')
    if not args.preflight and not all((args.test_csv, args.data_root, args.output)):
        raise ValueError('Evaluation requires --test-csv, --data-root and --output')
    if not args.preflight:
        if manifest['status'] != 'READY_FOR_ONE_TEST_PASS':
            raise RuntimeError('Evaluation is blocked until GPU single-batch acceptance and final freeze')
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        expected_test_hash = manifest.get('test_csv_sha256')
        if not expected_test_hash or sha256(args.test_csv) != expected_test_hash:
            raise RuntimeError('Independent test CSV does not match the final freeze')
    sys.path.insert(0, str(Path(args.code).resolve()))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
    import albumentations as A
    import pandas as pd
    import timm
    import torch
    from albumentations.pytorch import ToTensorV2
    from torch.utils.data import DataLoader
    from configs import load_config
    from data import MultiTaskDataset
    from metrics import evaluate
    from models import build_model
    from utils import multi_task_collate_fn

    config = load_config(args.config)
    tasks = json.loads(Path(args.task_schema).read_text(encoding='utf-8'))
    config.set_task_configs_from_dataset(tasks)
    assert len(tasks) == len({task['task_id'] for task in tasks}) == 27
    assert {task['task_name'] for task in tasks} == set(METRICS)
    assert int(config.image_size) == 256
    assert config.get('data.augmentation.normalize') == entry['normalize']

    # The complete final state dict replaces initialization weights. This
    # prevents a network request on a GPU instance with no pretrained cache.
    original_create = timm.create_model

    def offline_create(*a, **kw):
        kw['pretrained'] = False
        return original_create(*a, **kw)

    timm.create_model = offline_create
    try:
        # Build structure without allocating a second initialized parameter
        # copy. The frozen state dict below materializes every persistent
        # parameter and buffer after strict key/shape validation.
        with torch.device('meta'):
            model = build_model(config)
    finally:
        timm.create_model = original_create
    # Keep peak host memory below the 2 GiB cgroup limit used by the target
    # instance. The mapped tensors replace initialized parameter storage while
    # retaining strict key/shape checks.
    state = torch.load(args.weights, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    # Meta construction intentionally leaves deterministic non-persistent
    # buffers out of the checkpoint. Materialize only those buffers, then call
    # timm's buffer-only initializer; never reset any loaded parameter.
    for module_name, module in model.named_modules():
        own_meta_buffers = [(name, value) for name, value in module.named_buffers(recurse=False)
                            if value.is_meta]
        if not own_meta_buffers:
            continue
        init_buffers = getattr(module, '_init_buffers', None)
        if not callable(init_buffers):
            raise RuntimeError(
                f'No buffer-only initializer for {module_name}: '
                f'{[name for name, _ in own_meta_buffers]}'
            )
        for buffer_name, value in own_meta_buffers:
            setattr(module, buffer_name, torch.empty_like(value, device='cpu'))
        init_buffers()
    # Baseline's LoRA wrappers keep their default runtime scale as ordinary
    # tensor attributes (not parameters or registered buffers). Meta-based
    # construction therefore leaves these scalar defaults on meta even after
    # a strict checkpoint load. Restore the original constructor value 1.0.
    for module in model.modules():
        for name in ('runtime_scale', 'runtime_scale_q', 'runtime_scale_k', 'runtime_scale_v'):
            value = getattr(module, name, None)
            if isinstance(value, torch.Tensor) and value.is_meta:
                setattr(module, name, torch.tensor(1.0))
    remaining_meta = [name for name, value in list(model.named_parameters()) + list(model.named_buffers())
                      if value.is_meta]
    if remaining_meta:
        raise RuntimeError(f'Unmaterialized meta tensors after strict load: {remaining_meta}')
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != entry['expected_parameters']:
        raise RuntimeError(f'Parameter count mismatch: {parameters}')
    del state
    result = {
        'name': args.name,
        'weight_sha256': sha256(args.weights),
        'config_sha256': sha256(args.config),
        'task_count': len(tasks),
        'parameters': parameters,
        'input_size': 256,
        'status': 'CPU_PREFLIGHT_PASS',
    }
    if args.preflight:
        print(json.dumps(result, indent=2))
        return

    test = pd.read_csv(args.test_csv)
    assert test.task_id.nunique() == 27
    assert set(test.task_id) == {task['task_id'] for task in tasks}
    expected = {(task['task_id'], task['task_name'], int(task['num_classes'])) for task in tasks}
    observed = {(row.task_id, row.task_name, int(row.num_classes))
                for row in test[['task_id', 'task_name', 'num_classes']].drop_duplicates().itertuples()}
    assert observed == expected
    normalize = config.get('data.augmentation.normalize')
    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=normalize['mean'], std=normalize['std']),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'],
                               clip=True, min_visibility=0.1),
       keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
    dataset = MultiTaskDataset(data_root=args.data_root, dataframe=test, transforms=transform)
    loader = DataLoader(dataset, batch_size=int(config.batch_size), shuffle=False,
                        num_workers=int(args.workers), collate_fn=multi_task_collate_fn)
    assert torch.cuda.is_available()
    model.cuda().eval()
    metrics, predictions = evaluate(model, loader, 'cuda', tasks, return_predictions=True)
    assert set(metrics['Task ID']) == {task['task_id'] for task in tasks}
    for task in tasks:
        row = metrics.loc[metrics['Task ID'] == task['task_id']].iloc[0]
        assert all(metric in row.index for metric in METRICS[task['task_name']])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output / 'task_metrics.csv', index=False)
    predictions.to_csv(output / 'classification_predictions.csv', index=False)
    result.update(status='EVALUATED', test_csv_sha256=sha256(args.test_csv),
                  test_rows=len(test), metrics_sha256=sha256(output / 'task_metrics.csv'))
    (output / 'run_manifest.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('name', 'code', 'config', 'weights', 'task-schema'):
        parser.add_argument('--' + option, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--test-csv')
    parser.add_argument('--data-root')
    parser.add_argument('--output')
    parser.add_argument('--workers', type=int, default=4)
    main(parser.parse_args())
