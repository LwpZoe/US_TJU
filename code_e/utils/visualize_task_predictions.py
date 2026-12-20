import argparse
import sys
from pathlib import Path

# Add project root so that configs, models, train, and metrics
# can be imported when this file is executed from utils/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from configs import load_config
from models import build_model
from train import build_dataloaders
from metrics import calculate_dice_coefficient
from metrics import calculate_hausdorff_distance
from metrics import calculate_iou
from metrics import calculate_mre


def denormalize_image(image_tensor):
    """Convert normalized CHW tensor to RGB uint8 image."""
    image = image_tensor.detach().cpu().float().numpy()
    image = np.transpose(image, (1, 2, 0))

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image = image * std + mean
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).astype(np.uint8)


def decode_detection_output(outputs):
    """Decode CenterNet-style output into normalized boxes."""
    heatmap = outputs["heatmap"]
    size = outputs["size"]
    offset = outputs["offset"]

    batch_size, _, height, width = heatmap.shape
    scores = heatmap.view(batch_size, -1)
    _, best_indices = torch.max(scores, dim=1)

    best_h = best_indices // width
    best_w = best_indices % width

    boxes = torch.zeros(
        (batch_size, 4),
        device=heatmap.device,
    )

    for i in range(batch_size):
        h = best_h[i]
        w = best_w[i]

        off_x = offset[i, 0, h, w]
        off_y = offset[i, 1, h, w]

        cx = (w.float() + off_x) / width
        cy = (h.float() + off_y) / height

        box_w = size[i, 0, h, w] / width
        box_h = size[i, 1, h, w] / height

        x1 = cx - 0.5 * box_w
        y1 = cy - 0.5 * box_h
        x2 = cx + 0.5 * box_w
        y2 = cy + 0.5 * box_h

        if getattr(decode_detection_output, "debug", False):
            size_h_map = size[i, 1]
            positive_size_h = (size_h_map > 1e-6).sum().item()

            print(
                "SIZE_H_STATS",
                "i=", int(i),
                "max=", float(
                    size_h_map.max().detach().cpu()
                ),
                "mean=", float(
                    size_h_map.mean().detach().cpu()
                ),
                "positive_count=", int(positive_size_h),
                "selected=", float(
                    size_h_map[h, w].detach().cpu()
                ),
            )
            print(
                "DETECTION_DECODE_DEBUG",
                "i=", int(i),
                "score=", float(heatmap[i, 0, h, w].detach().cpu()),
                "best_h=", int(h.detach().cpu()),
                "best_w=", int(w.detach().cpu()),
                "size_w=", float(size[i, 0, h, w].detach().cpu()),
                "size_h=", float(size[i, 1, h, w].detach().cpu()),
                "off_x=", float(off_x.detach().cpu()),
                "off_y=", float(off_y.detach().cpu()),
                "box=",
                [
                    float(x1.detach().cpu()),
                    float(y1.detach().cpu()),
                    float(x2.detach().cpu()),
                    float(y2.detach().cpu()),
                ],
            )
        
        boxes[i] = torch.stack([x1, y1, x2, y2]).clamp(0.0, 1.0)

    return boxes


def draw_box(ax, box, image_width, image_height, color, label):
    if box is None:
        return

    x1, y1, x2, y2 = box

    # Labels are normalized in the dataset
    x1 *= image_width
    x2 *= image_width
    y1 *= image_height
    y2 *= image_height

    rect = plt.Rectangle(
        (x1, y1),
        max(0.0, x2 - x1),
        max(0.0, y2 - y1),
        fill=False,
        linewidth=2,
        edgecolor=color,
        label=label,
    )
    ax.add_patch(rect)


def save_segmentation_visualization(
    image,
    true_mask,
    pred_mask,
    task_id,
    sample_index,
    output_dir,
    dice,
    hd,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    image_np = denormalize_image(image)
    true_mask = true_mask.detach().cpu().numpy()
    pred_mask = pred_mask.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(image_np)
    axes[0].set_title("Image")

    axes[1].imshow(true_mask, cmap="tab20", interpolation="nearest")
    axes[1].set_title("Ground truth")

    axes[2].imshow(pred_mask, cmap="tab20", interpolation="nearest")
    axes[2].set_title("Prediction")

    axes[3].imshow(image_np)
    axes[3].imshow(
        pred_mask,
        cmap="tab20",
        alpha=0.45,
        interpolation="nearest",
    )
    axes[3].set_title(
        f"Overlay\nDSC={dice:.4f}, HD={hd:.2f}px"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"{task_id} | sample {sample_index}")
    plt.tight_layout()
    plt.savefig(
        output_dir / f"{task_id}_sample_{sample_index:03d}.png",
        dpi=250,
    )
    plt.close(fig)


def save_detection_visualization(
    image,
    true_box,
    pred_box,
    task_id,
    sample_index,
    output_dir,
    iou,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    image_np = denormalize_image(image)
    height, width = image_np.shape[:2]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image_np)

    valid_true = true_box is not None and np.all(true_box >= 0)
    valid_pred = pred_box is not None and np.all(pred_box >= 0)

    if valid_true:
        draw_box(
            ax,
            true_box.copy(),
            width,
            height,
            "lime",
            "Ground truth",
        )

    if valid_pred:
        draw_box(
            ax,
            pred_box.copy(),
            width,
            height,
            "red",
            "Prediction",
        )

    ax.set_title(f"{task_id} | IoU={iou:.4f}")
    ax.axis("off")

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="upper right")

    plt.tight_layout()
    plt.savefig(
        output_dir / f"{task_id}_sample_{sample_index:03d}.png",
        dpi=250,
    )
    plt.close(fig)


def save_regression_visualization(
    image,
    true_coords,
    pred_coords,
    task_id,
    sample_index,
    output_dir,
    mre,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    image_np = denormalize_image(image)
    height, width = image_np.shape[:2]

    true_coords = true_coords.detach().cpu().numpy().reshape(-1, 2)
    pred_coords = pred_coords.detach().cpu().numpy().reshape(-1, 2)

    true_px = true_coords.copy()
    pred_px = pred_coords.copy()

    true_px[:, 0] *= width
    true_px[:, 1] *= height
    pred_px[:, 0] *= width
    pred_px[:, 1] *= height

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image_np)

    ax.scatter(
        true_px[:, 0],
        true_px[:, 1],
        c="lime",
        s=45,
        label="Ground truth",
    )

    ax.scatter(
        pred_px[:, 0],
        pred_px[:, 1],
        c="red",
        s=45,
        marker="x",
        label="Prediction",
    )

    for point_idx, (true_point, pred_point) in enumerate(
        zip(true_px, pred_px)
    ):
        ax.plot(
            [true_point[0], pred_point[0]],
            [true_point[1], pred_point[1]],
            color="yellow",
            linewidth=1,
        )

        ax.text(
            true_point[0],
            true_point[1],
            str(point_idx + 1),
            color="white",
            fontsize=9,
        )

    ax.set_title(f"{task_id} | MRE={mre:.2f}px")
    ax.axis("off")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(
        output_dir / f"{task_id}_sample_{sample_index:03d}.png",
        dpi=250,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-task", type=int, default=5)
    args = parser.parse_args()

    config = load_config(args.config)
    _, val_loader = build_dataloaders(config)

    model = build_model(config).to(config.device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=config.device,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    output_dir = Path(args.output_dir)
    seg_dir = output_dir / "segmentation_predictions"
    det_dir = output_dir / "detection_predictions"
    reg_dir = output_dir / "regression_predictions"

    task_configs = config.get_task_configs()
    task_id_to_name = {
        cfg["task_id"]: cfg["task_name"]
        for cfg in task_configs
    }

    saved_count = {
        "segmentation": {},
        "detection": {},
        "Regression": {},
    }

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(config.device)
            labels = batch["label"]
            task_ids = batch["task_id"]

            for task_id in sorted(set(task_ids)):
                task_indices = [
                    i for i, current_id in enumerate(task_ids)
                    if current_id == task_id
                ]

                task_name = task_id_to_name[task_id]
                task_count = saved_count.setdefault(task_name, {})
                current_count = task_count.get(task_id, 0)

                if current_count >= args.samples_per_task:
                    continue

                task_images = images[task_indices]
                task_labels = torch.stack(
                    [labels[i] for i in task_indices],
                    dim=0,
                )

                outputs = model(
                    task_images,
                    task_id=task_id,
                )

                if (
                    task_name == "segmentation"
                    and isinstance(outputs, tuple)
                ):
                    outputs = outputs[0]

                if (
                    task_name == "Regression"
                    and isinstance(outputs, tuple)
                ):
                    outputs = outputs[0]

                if task_name == "segmentation":
                    pred_masks = torch.argmax(outputs, dim=1)

                    for local_idx in range(len(task_indices)):
                        if current_count >= args.samples_per_task:
                            break

                        true_mask = task_labels[local_idx]
                        pred_mask = pred_masks[local_idx]

                        dice = calculate_dice_coefficient(
                            true_mask.unsqueeze(0),
                            outputs[local_idx].unsqueeze(0),
                        )

                        hd = calculate_hausdorff_distance(
                            true_mask.unsqueeze(0),
                            outputs[local_idx].unsqueeze(0),
                        )

                        save_segmentation_visualization(
                            image=task_images[local_idx],
                            true_mask=true_mask,
                            pred_mask=pred_mask,
                            task_id=task_id,
                            sample_index=current_count,
                            output_dir=seg_dir,
                            dice=dice,
                            hd=hd,
                        )

                        current_count += 1

                    task_count[task_id] = current_count

                elif task_name == "detection":
                    if not (
                        isinstance(outputs, dict)
                        and "heatmap" in outputs
                    ):
                        continue
                    
                    decode_detection_output.debug = (
                        task_id == "spinal_cord_injury_loc"
                    )
                    pred_boxes = decode_detection_output(outputs)

                    for local_idx in range(len(task_indices)):
                        if current_count >= args.samples_per_task:
                            break

                        true_box = task_labels[local_idx]
                        pred_box = pred_boxes[local_idx]

                        valid = bool(
                            torch.all(true_box >= 0).item()
                        )

                        if valid:
                            iou = calculate_iou(
                                true_box.unsqueeze(0),
                                pred_box.unsqueeze(0),
                            )
                            true_box_np = (
                                true_box.detach()
                                .cpu()
                                .numpy()
                            )
                        else:
                            iou = 0.0
                            true_box_np = None

                        save_detection_visualization(
                            image=task_images[local_idx],
                            true_box=true_box_np,
                            pred_box=(
                                pred_box.detach()
                                .cpu()
                                .numpy()
                            ),
                            task_id=task_id,
                            sample_index=current_count,
                            output_dir=det_dir,
                            iou=float(iou),
                        )

                        current_count += 1

                    task_count[task_id] = current_count

                elif task_name == "Regression":
                    for local_idx in range(len(task_indices)):
                        if current_count >= args.samples_per_task:
                            break

                        true_coords = task_labels[local_idx]
                        pred_coords = outputs[local_idx]

                        mre = calculate_mre(
                            true_coords.unsqueeze(0),
                            pred_coords.unsqueeze(0),
                            image_size=(
                                task_images.shape[-2],
                                task_images.shape[-1],
                            ),
                        )

                        save_regression_visualization(
                            image=task_images[local_idx],
                            true_coords=true_coords,
                            pred_coords=pred_coords,
                            task_id=task_id,
                            sample_index=current_count,
                            output_dir=reg_dir,
                            mre=mre,
                        )

                        current_count += 1

                    task_count[task_id] = current_count

    print(f"Segmentation visualizations: {seg_dir}")
    print(f"Detection visualizations: {det_dir}")
    print(f"Regression visualizations: {reg_dir}")


if __name__ == "__main__":
    main()