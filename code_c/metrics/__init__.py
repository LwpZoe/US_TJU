"""
Metrics and evaluation utilities.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
    accuracy_score,
)
from scipy.spatial.distance import directed_hausdorff


def calculate_dice_coefficient(y_true, y_pred_logits):
    """Calculate foreground Dice coefficient for segmentation."""
    # Ensure both tensors are on the same device
    y_pred_logits = y_pred_logits.float()
    y_true = y_true.to(y_pred_logits.device).long()

    y_pred_mask = torch.argmax(y_pred_logits, dim=1)
    num_classes = y_pred_logits.shape[1]

    y_true_one_hot = F.one_hot(
        y_true,
        num_classes=num_classes,
    ).permute(0, 3, 1, 2).float()

    y_pred_one_hot = F.one_hot(
        y_pred_mask.long(),
        num_classes=num_classes,
    ).permute(0, 3, 1, 2).float()

    # foreground only
    intersection = torch.sum(y_true_one_hot[:, 1:] * y_pred_one_hot[:, 1:])
    union = torch.sum(y_true_one_hot[:, 1:]) + torch.sum(y_pred_one_hot[:, 1:])
    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
    return float(dice.item())


def _extract_contour_points(mask_2d):
    """Extract foreground contour points from a binary mask."""
    mask_np = mask_2d.detach().cpu().numpy() if torch.is_tensor(mask_2d) else np.asarray(mask_2d)
    pts = np.argwhere(mask_np > 0)
    return pts


def calculate_hausdorff_distance(y_true, y_pred_logits):
    """Calculate symmetric foreground Hausdorff distance in pixels."""
    y_pred_mask = torch.argmax(y_pred_logits, dim=1)

    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred_mask.detach().cpu().numpy()

    num_classes = y_pred_logits.shape[1]
    hd_values = []

    for batch_idx in range(y_true_np.shape[0]):
        for class_idx in range(1, num_classes):
            true_points = np.argwhere(
                y_true_np[batch_idx] == class_idx
            )
            pred_points = np.argwhere(
                y_pred_np[batch_idx] == class_idx
            )

            if len(true_points) == 0 and len(pred_points) == 0:
                continue

            if len(true_points) == 0 or len(pred_points) == 0:
                height, width = y_true_np.shape[-2:]
                hd_values.append(float(max(height, width)))
                continue

            d1 = directed_hausdorff(
                true_points,
                pred_points,
            )[0]

            d2 = directed_hausdorff(
                pred_points,
                true_points,
            )[0]

            hd_values.append(float(max(d1, d2)))

    return float(np.mean(hd_values)) if hd_values else 0.0


def calculate_auc(y_true, y_pred_logits):
    """Calculate AUC for classification.

    Binary: use positive-class probability.
    Multiclass: macro one-vs-rest AUC.
    """
    y_true_np = y_true.detach().cpu().numpy()
    probs = torch.softmax(y_pred_logits, dim=1).detach().cpu().numpy()

    n_classes = probs.shape[1]
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true_np, probs[:, 1]))
        else:
            return float(roc_auc_score(y_true_np, probs, multi_class='ovr', average='macro'))
    except Exception:
        return float('nan')


def calculate_f1_score(y_true, y_pred_logits):
    """Calculate macro-F1 score."""
    y_pred = torch.argmax(y_pred_logits, dim=1).detach().cpu().numpy()
    y_true = y_true.detach().cpu().numpy()
    return float(f1_score(y_true, y_pred, average='macro', zero_division=0))


def calculate_mcc(y_true, y_pred_logits):
    """Calculate Matthews Correlation Coefficient."""
    y_pred = torch.argmax(y_pred_logits, dim=1).detach().cpu().numpy()
    y_true = y_true.detach().cpu().numpy()
    try:
        return float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        return float('nan')


def calculate_iou(y_true, y_pred):
    """Calculate IoU for detection."""
    y_true = y_true.detach().cpu().numpy()
    y_pred = y_pred.detach().cpu().numpy()
    batch_ious = []

    for i in range(y_true.shape[0]):
        box_true, box_pred = y_true[i], y_pred[i]
        xA = max(box_true[0], box_pred[0])
        yA = max(box_true[1], box_pred[1])
        xB = min(box_true[2], box_pred[2])
        yB = min(box_true[3], box_pred[3])

        inter_area = max(0, xB - xA) * max(0, yB - yA)
        box_true_area = max(0, box_true[2] - box_true[0]) * max(0, box_true[3] - box_true[1])
        box_pred_area = max(0, box_pred[2] - box_pred[0]) * max(0, box_pred[3] - box_pred[1])
        union_area = box_true_area + box_pred_area - inter_area
        iou = inter_area / (union_area + 1e-6)
        batch_ious.append(iou)

    return float(np.mean(batch_ious)) if batch_ious else 0.0


def calculate_mre(y_true, y_pred, image_size=(224, 224)):
    """Calculate Mean Radial Error (pixels) for regression."""
    h, w = image_size
    y_true_px = y_true.detach().cpu().numpy().copy()
    y_pred_px = y_pred.detach().cpu().numpy().copy()

    y_true_px[:, 0::2] *= w
    y_true_px[:, 1::2] *= h
    y_pred_px[:, 0::2] *= w
    y_pred_px[:, 1::2] *= h

    # radial error per point, then average over points per sample
    num_points = y_true_px.shape[1] // 2
    true_xy = y_true_px.reshape(-1, num_points, 2)
    pred_xy = y_pred_px.reshape(-1, num_points, 2)

    per_point_dist = np.sqrt(np.sum((true_xy - pred_xy) ** 2, axis=2))
    per_sample_mre = per_point_dist.mean(axis=1)

    return float(np.mean(per_sample_mre))


def evaluate(
    model,
    val_loader,
    device,
    task_configs,
    return_predictions=False,
    prediction_output_dir=None,
):
    """
    Evaluation loop supporting multi-task batches.
    Returns a dataframe with task-level metrics.
    """
    model.eval()
    task_metrics = defaultdict(lambda: defaultdict(list))
    task_id_to_name = {
        cfg['task_id']: cfg['task_name']
        for cfg in task_configs
    }

    # Used only when return_predictions=True
    classification_predictions = []


    with torch.no_grad():
        loop = tqdm(val_loader, desc="[Validation]", leave=False)
        for batch in loop:
            images = batch['image'].to(device)
            labels = batch['label']
            task_ids = batch['task_id']
            image_paths = batch.get("image_path", [None] * len(task_ids))
            sample_ids = batch.get("sample_id", [None] * len(task_ids))
            dataset_indices = batch.get("dataset_index", [None] * len(task_ids))
            unique_tasks_in_batch = set(task_ids)

            for task_id in unique_tasks_in_batch:
                task_indices = [i for i, t_id in enumerate(task_ids) if t_id == task_id]
                task_images = images[task_indices]
                task_labels_list = [labels[i] for i in task_indices]
                task_labels = torch.stack(task_labels_list, 0)

                outputs = model(task_images, task_id=task_id)
                task_name = task_id_to_name[task_id]

                if task_name == 'segmentation' and isinstance(outputs, tuple):
                    outputs = outputs[0]

                if task_name == 'Regression' and isinstance(outputs, tuple):
                    outputs = outputs[0]

                if task_name == 'classification':
                    task_metrics[task_id]['AUC'].append(
                        calculate_auc(task_labels, outputs)
                    )
                    task_metrics[task_id]['F1'].append(
                        calculate_f1_score(task_labels, outputs)
                    )
                    task_metrics[task_id]['MCC'].append(
                        calculate_mcc(task_labels, outputs)
                    )

                    # Save per-sample predictions only when requested
                    if return_predictions:
                        true_labels = (
                            task_labels.detach()
                            .cpu()
                            .numpy()
                            .astype(int)
                        )

                        probabilities = (
                            torch.softmax(outputs, dim=1)
                            .detach()
                            .cpu()
                            .numpy()
                        )

                        predicted_labels = probabilities.argmax(axis=1)
                        
                        for sample_idx in range(len(true_labels)):
                            global_idx = task_indices[sample_idx]
                            record = {
                                "task_id": task_id,
                                "task_name": task_name,
                                "sample_id": sample_ids[global_idx],
                                "image_path": image_paths[global_idx],
                                "dataset_index": dataset_indices[global_idx],
                                "true_label": int(true_labels[sample_idx]),
                                "pred_label": int(predicted_labels[sample_idx]),
                            }

                            for class_idx in range(probabilities.shape[1]):
                                record[f'prob_class_{class_idx}'] = float(
                                    probabilities[sample_idx, class_idx]
                                )

                            classification_predictions.append(record)

                elif task_name == 'segmentation':
                    task_metrics[task_id]['Dice'].append(calculate_dice_coefficient(task_labels.to(device), outputs))
                    task_metrics[task_id]['HD'].append(calculate_hausdorff_distance(task_labels.to(device), outputs))

                elif task_name == 'Regression':
                    image_size = (task_images.shape[-2], task_images.shape[-1])
                    mre = calculate_mre(task_labels, outputs, image_size=image_size)
                    task_metrics[task_id]['MRE'].append(mre)

                elif task_name == 'detection':
                    if isinstance(outputs, dict) and 'heatmap' in outputs:
                        heatmap = outputs['heatmap']
                        size = outputs['size']
                        offset = outputs['offset']
                        batch_size, _, h, w = heatmap.shape
                        scores = heatmap.view(batch_size, -1)
                        _, best_indices = torch.max(scores, dim=1)

                        best_h = best_indices // w
                        best_w = best_indices % w

                        final_boxes = torch.zeros((batch_size, 4), device=device)
                        for i in range(batch_size):
                            off_x = offset[i, 0, best_h[i], best_w[i]]
                            off_y = offset[i, 1, best_h[i], best_w[i]]
                            cx = (best_w[i].float() + off_x) / w
                            cy = (best_h[i].float() + off_y) / h
                            box_w = size[i, 0, best_h[i], best_w[i]] / w
                            box_h = size[i, 1, best_h[i], best_w[i]] / h
                            x1 = cx - box_w * 0.5
                            y1 = cy - box_h * 0.5
                            x2 = cx + box_w * 0.5
                            y2 = cy + box_h * 0.5
                            final_boxes[i] = torch.stack([x1, y1, x2, y2]).clamp(0.0, 1.0)

                        valid_mask = (task_labels >= 0).all(dim=1)
                        if valid_mask.any():
                            task_metrics[task_id]['IoU'].append(
                                calculate_iou(task_labels[valid_mask], final_boxes[valid_mask])
                            )
                    else:
                        batch_size, _, h, w = outputs.shape
                        scores = outputs[:, 4, :, :].view(batch_size, -1)
                        _, best_indices = torch.max(scores, dim=1)

                        best_h = best_indices // w
                        best_w = best_indices % w

                        final_boxes = torch.zeros((batch_size, 4), device=device)
                        for i in range(batch_size):
                            final_boxes[i] = outputs[i, :4, best_h[i], best_w[i]]

                        valid_mask = (task_labels >= 0).all(dim=1)
                        if valid_mask.any():
                            task_metrics[task_id]['IoU'].append(
                                calculate_iou(task_labels[valid_mask], final_boxes[valid_mask])
                            )

    results = []
    sorted_task_ids = sorted(list(task_id_to_name.keys()))
    for task_id in sorted_task_ids:
        if task_id in task_metrics:
            task_name = task_id_to_name[task_id]
            result_row = {'Task ID': task_id, 'Task Name': task_name}
            for metric_name, values in task_metrics[task_id].items():
                vals = [v for v in values if pd.notna(v)]
                result_row[metric_name] = float(np.mean(vals)) if vals else np.nan
            results.append(result_row)

    results_df = pd.DataFrame(results)

    if return_predictions:
        prediction_df = pd.DataFrame(classification_predictions)

        if prediction_output_dir is not None:
            prediction_output_dir = Path(prediction_output_dir)
            prediction_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            prediction_path = (
                prediction_output_dir
                / 'classification_predictions.csv'
            )

            prediction_df.to_csv(
                prediction_path,
                index=False,
                encoding='utf-8',
            )

            print(
                f"Classification predictions saved to: "
                f"{prediction_path}"
            )

        return results_df, prediction_df

    return results_df


__all__ = [
    'calculate_dice_coefficient',
    'calculate_hausdorff_distance',
    'calculate_auc',
    'calculate_f1_score',
    'calculate_mcc',
    'calculate_iou',
    'calculate_mre',
    'evaluate'
]
# Versioned full-dataset evaluator for v3 five-fold runs.
from .extended import evaluate

