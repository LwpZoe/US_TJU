import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def plot_confusion_matrices(task_df, task_id, task_name, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = task_df["true_label"].astype(int).to_numpy()
    y_pred = task_df["pred_label"].astype(int).to_numpy()

    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Raw confusion matrix
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"{task_id} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / f"{task_id}_confusion_matrix_raw.png", dpi=300)
    plt.close()

    # Row-normalized confusion matrix
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"{task_id} - Row-normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        output_dir / f"{task_id}_confusion_matrix_normalized.png",
        dpi=300,
    )
    plt.close()

    # Save numerical matrices
    pd.DataFrame(
        cm,
        index=[f"true_{x}" for x in labels],
        columns=[f"pred_{x}" for x in labels],
    ).to_csv(
        output_dir / f"{task_id}_confusion_matrix_raw.csv",
        encoding="utf-8",
    )

    pd.DataFrame(
        cm_norm,
        index=[f"true_{x}" for x in labels],
        columns=[f"pred_{x}" for x in labels],
    ).to_csv(
        output_dir / f"{task_id}_confusion_matrix_normalized.csv",
        encoding="utf-8",
    )


def plot_roc_curve(task_df, task_id, output_dir):
    prob_cols = sorted(
        [
            c for c in task_df.columns
            if c.startswith("prob_class_")
        ],
        key=lambda x: int(x.split("_")[-1]),
    )

    if not prob_cols:
        print(f"[Skip ROC] {task_id}: no probability columns found")
        return

    y_true = task_df["true_label"].astype(int).to_numpy()
    probabilities = task_df[prob_cols].astype(float).to_numpy()
    n_classes = probabilities.shape[1]

    plt.figure(figsize=(8, 7))

    if n_classes == 2:
        # Binary ROC
        if len(np.unique(y_true)) < 2:
            print(f"[Skip ROC] {task_id}: only one true class present")
            plt.close()
            return

        fpr, tpr, _ = roc_curve(y_true, probabilities[:, 1])
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"Class 1 vs rest (AUC={roc_auc:.4f})",
        )

    else:
        # Multiclass one-vs-rest ROC
        class_labels = np.arange(n_classes)
        y_true_bin = label_binarize(
            y_true,
            classes=class_labels,
        )

        plotted = 0

        for class_idx in class_labels:
            if y_true_bin[:, class_idx].sum() == 0:
                continue
            if y_true_bin[:, class_idx].sum() == len(y_true):
                continue

            fpr, tpr, _ = roc_curve(
                y_true_bin[:, class_idx],
                probabilities[:, class_idx],
            )
            roc_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                linewidth=1.5,
                label=f"Class {class_idx} (AUC={roc_auc:.4f})",
            )
            plotted += 1

        if plotted == 0:
            print(f"[Skip ROC] {task_id}: no valid one-vs-rest class")
            plt.close()
            return

        # Macro-average ROC
        all_fpr = np.unique(
            np.concatenate(
                [
                    roc_curve(
                        y_true_bin[:, class_idx],
                        probabilities[:, class_idx],
                    )[0]
                    for class_idx in class_labels
                    if (
                        y_true_bin[:, class_idx].sum() > 0
                        and y_true_bin[:, class_idx].sum() < len(y_true)
                    )
                ]
            )
        )

        mean_tpr = np.zeros_like(all_fpr)

        valid_classes = [
            class_idx
            for class_idx in class_labels
            if (
                y_true_bin[:, class_idx].sum() > 0
                and y_true_bin[:, class_idx].sum() < len(y_true)
            )
        ]

        for class_idx in valid_classes:
            fpr, tpr, _ = roc_curve(
                y_true_bin[:, class_idx],
                probabilities[:, class_idx],
            )
            mean_tpr += np.interp(all_fpr, fpr, tpr)

        mean_tpr /= len(valid_classes)
        macro_auc = auc(all_fpr, mean_tpr)

        plt.plot(
            all_fpr,
            mean_tpr,
            color="black",
            linestyle="--",
            linewidth=2,
            label=f"Macro-average (AUC={macro_auc:.4f})",
        )

    plt.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle=":",
        linewidth=1.5,
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{task_id} - ROC Curve")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / f"{task_id}_roc.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Generate classification confusion matrices and ROC curves."
    )
    parser.add_argument(
        "--prediction-csv",
        required=True,
        type=str,
        help="Path to classification_predictions.csv",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Output directory for diagnostic plots",
    )

    args = parser.parse_args()

    prediction_csv = Path(args.prediction_csv)
    output_dir = Path(args.output_dir)

    if not prediction_csv.exists():
        raise FileNotFoundError(
            f"Prediction CSV not found: {prediction_csv}"
        )

    df = pd.read_csv(prediction_csv)

    required_columns = {
        "task_id",
        "task_name",
        "true_label",
        "pred_label",
    }
    missing = required_columns - set(df.columns)

    if missing:
        raise KeyError(
            f"Missing columns: {sorted(missing)}"
        )

    cm_dir = output_dir / "confusion_matrix"
    roc_dir = output_dir / "roc_curves"

    cm_dir.mkdir(parents=True, exist_ok=True)
    roc_dir.mkdir(parents=True, exist_ok=True)

    for (task_id, task_name), task_df in df.groupby(
        ["task_id", "task_name"],
        sort=True,
    ):
        task_id = str(task_id)
        task_name = str(task_name)

        print(
            f"Processing {task_id} "
            f"({task_name}), samples={len(task_df)}"
        )

        plot_confusion_matrices(
            task_df=task_df,
            task_id=task_id,
            task_name=task_name,
            output_dir=cm_dir,
        )

        plot_roc_curve(
            task_df=task_df,
            task_id=task_id,
            output_dir=roc_dir,
        )

    print(f"Confusion matrices saved to: {cm_dir}")
    print(f"ROC curves saved to: {roc_dir}")


if __name__ == "__main__":
    main()