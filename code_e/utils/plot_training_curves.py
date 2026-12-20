import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


TASK_FAMILIES = {
    "classification": ["AUC", "F1", "MCC"],
    "segmentation": ["Dice", "HD"],
    "detection": ["IoU"],
    "Regression": ["MRE"],
}


def save_loss_curves(log_dir: Path, output_dir: Path):
    loss_path = log_dir / "train_losses.csv"

    if not loss_path.exists():
        print(f"[Skip] Missing file: {loss_path}")
        return

    df = pd.read_csv(loss_path)
    epoch_col = "epoch"

    output_dir.mkdir(parents=True, exist_ok=True)

    loss_cols = [
        c for c in df.columns
        if c.endswith("_loss_mean")
    ]

    if not loss_cols:
        print("[Skip] No task loss columns found.")
        return

    # Overall loss
    df["avg_train_loss"] = df[loss_cols].mean(axis=1, skipna=True)

    plt.figure(figsize=(10, 6))
    plt.plot(
        df[epoch_col],
        df["avg_train_loss"],
        marker="o",
        linewidth=2,
        label="Average train loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Overall Training Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_overall.png", dpi=300)
    plt.close()

    # Loss by task
    plt.figure(figsize=(16, 9))

    for col in loss_cols:
        task_id = col.replace("_loss_mean", "")
        plt.plot(
            df[epoch_col],
            df[col],
            linewidth=1.2,
            alpha=0.75,
            label=task_id,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss by Task")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_by_task.png", dpi=300)
    plt.close()

    print(f"Saved loss plots to: {output_dir}")


def save_metric_curves(log_dir: Path, output_dir: Path):
    metric_path = log_dir / "val_metrics.csv"

    if not metric_path.exists():
        print(f"[Skip] Missing file: {metric_path}")
        return

    df = pd.read_csv(metric_path)

    required_cols = {"epoch", "task_id", "task_name"}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns in val_metrics.csv: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Normalize task name casing
    df["task_family"] = df["task_name"].astype(str).str.lower()

    for family, metrics in TASK_FAMILIES.items():
        family_key = family.lower()
        family_df = df[df["task_family"] == family_key].copy()

        if family_df.empty:
            print(f"[Skip] No validation data for {family}.")
            continue

        family_dir = output_dir / family_key
        family_dir.mkdir(parents=True, exist_ok=True)

        for metric in metrics:
            if metric not in family_df.columns:
                print(f"[Skip] {family}: missing metric {metric}")
                continue

            plt.figure(figsize=(12, 7))

            for task_id, task_df in family_df.groupby("task_id"):
                task_df = task_df.sort_values("epoch")
                plt.plot(
                    task_df["epoch"],
                    task_df[metric],
                    marker="o",
                    linewidth=1.5,
                    label=str(task_id),
                )

            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.title(f"{family} validation {metric}")
            plt.grid(alpha=0.3)
            plt.legend(fontsize=7, ncol=2)
            
            if metric in {"HD", "MRE"}:
                plt.gca().invert_yaxis()

            plt.tight_layout()
            plt.savefig(
                family_dir / f"{metric.lower()}_by_task.png",
                dpi=300,
            )
            plt.close()

        print(f"Saved {family} metric plots to: {family_dir}")


def save_summary_curves(log_dir: Path, output_dir: Path):
    summary_path = log_dir / "training_summary.csv"

    if not summary_path.exists():
        print(f"[Skip] Missing file: {summary_path}")
        return

    df = pd.read_csv(summary_path)

    if "epoch" not in df.columns:
        raise KeyError("training_summary.csv must contain 'epoch'.")

    output_dir.mkdir(parents=True, exist_ok=True)

    metric_columns = [
        c for c in df.columns
        if c.startswith("avg_")
        and c not in {"avg_train_loss"}
    ]

    for col in metric_columns:
        if df[col].notna().sum() == 0:
            continue

        metric_name = col.replace("avg_", "").upper()

        plt.figure(figsize=(8, 5))
        plt.plot(
            df["epoch"],
            df[col],
            marker="o",
            linewidth=2,
        )
        plt.xlabel("Epoch")
        plt.ylabel(metric_name)
        plt.title(f"Average validation {metric_name}")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            output_dir / f"{col}.png",
            dpi=300,
        )
        plt.close()

    print(f"Saved summary plots to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot training losses and validation metrics."
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        required=True,
        help="Experiment log directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output plot directory",
    )

    args = parser.parse_args()

    log_dir = Path(args.log_dir)

    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory not found: {log_dir}")

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else log_dir / "plots"
    )

    save_loss_curves(log_dir, output_dir / "loss")
    save_metric_curves(log_dir, output_dir / "validation_metrics")
    save_summary_curves(log_dir, output_dir / "summary")

    print(f"All plots saved under: {output_dir}")


if __name__ == "__main__":
    main()