
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 16
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 14

from matplotlib.ticker import FormatStrFormatter

from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve
)

def _ensure_dir(p: Path):
    """Create directory if it does not exist."""
    p.mkdir(parents=True, exist_ok=True)

def _softmax(logits: np.ndarray) -> np.ndarray:
    """Convert logits to softmax probabilities."""
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def save_metrics_and_plots(
    labels: np.ndarray,
    logits: np.ndarray,
    out_dir: Path,
    thresholds: np.ndarray = np.linspace(0.05, 0.95, 19)
):
    """
    Save:
      - metrics.csv (accuracy, precision, recall, f1 @ threshold=0.5)
      - classification_report.md
      - confusion_matrix.png (threshold=0.5)
      - roc_curve.png/.svg (AUC)
      - pr_curve.png/.svg (AUPRC)
      - threshold_sweep.csv (accuracy, precision, recall, f1 vs threshold)
      - threshold_metrics_curve.png (Precision/Recall/F1 vs Threshold with best F1 marked)
      - confusion_matrix_best_f1.png (Confusion matrix at best-F1 threshold)
      - threshold_sweep_plot.png (Heatmap view of threshold sweep; optional if seaborn available)
      - best_threshold.txt (record of the selected threshold and metrics)
      - summary.md (short textual summary)
    """
    _ensure_dir(out_dir)

    # Positive-class probability (class index = 1)
    probs = _softmax(logits)[:, 1]
    preds_05 = (probs >= 0.5).astype(int)

    # --- Basic metrics @ 0.5 ---
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds_05, average="binary", zero_division=0)
    acc = accuracy_score(labels, preds_05)
    metrics_df = pd.DataFrame([{
        "threshold": 0.5,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1
    }])
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)

    # --- Classification report ---
    cls_rep = classification_report(labels, preds_05, digits=4)
    (out_dir / "classification_report.md").write_text(f"```\n{cls_rep}\n```", encoding="utf-8")

    import matplotlib as mpl
    mpl.rcParams["font.family"] = "Arial"

    # --- Confusion matrix @ threshold=0.5 ---
    cm = confusion_matrix(labels, preds_05)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, int(val), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png")
    plt.close(fig)

    # --- ROC curve ---
    fpr, tpr, roc_th = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png")
    fig.savefig(out_dir / "roc_curve.svg")
    plt.close(fig)

    # --- Precision-Recall curve ---
    precisions, recalls, pr_thresholds = precision_recall_curve(labels, probs)
    auprc = auc(recalls, precisions)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    ax.plot(recalls, precisions, label=f"AUPRC = {auprc:.4f}")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curve.png")
    fig.savefig(out_dir / "pr_curve.svg")
    plt.close(fig)

    # --- Threshold sweep (compute metrics across thresholds) ---
    rows = []
    for th in thresholds:
        preds = (probs >= th).astype(int)
        prec_t, rec_t, f1_t, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        acc_t = accuracy_score(labels, preds)
        rows.append({
            "threshold": th,
            "accuracy": acc_t,
            "precision": prec_t,
            "recall": rec_t,
            "f1": f1_t
        })
    rows_df = pd.DataFrame(rows).sort_values("threshold")
    rows_df.to_csv(out_dir / "threshold_sweep.csv", index=False)

    # --- Plot Precision/Recall/F1 vs Threshold and mark best F1 ---
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    ax.plot(rows_df["threshold"], rows_df["precision"], label="Precision")
    ax.plot(rows_df["threshold"], rows_df["recall"], label="Recall")
    ax.plot(rows_df["threshold"], rows_df["f1"], label="F1")
    best_idx = rows_df["f1"].idxmax()
    best_th = float(rows_df.loc[best_idx, "threshold"])
    best_f1 = float(rows_df.loc[best_idx, "f1"])
    ax.axvline(best_th, color="k", linestyle="--", alpha=0.6, label=f"Best F1 th={best_th:.2f}")
    ax.scatter([best_th], [best_f1], color="k", zorder=3)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_metrics_curve.png")
    plt.close(fig)

    # --- Confusion matrix at the best-F1 threshold ---
    preds_best = (probs >= best_th).astype(int)
    cm_best = confusion_matrix(labels, preds_best)
    prec_b, rec_b, f1_b, _ = precision_recall_fscore_support(labels, preds_best, average="binary", zero_division=0)
    acc_b = accuracy_score(labels, preds_best)

    # Record the selected threshold and metrics
    (out_dir / "best_threshold.txt").write_text(
        f"best_threshold_by_F1: {best_th:.6f}\n"
        f"accuracy: {acc_b:.6f}\nprecision: {prec_b:.6f}\nrecall: {rec_b:.6f}\nf1: {f1_b:.6f}\n",
        encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    im = ax.imshow(cm_best, cmap="Greens")
    ax.set_xlabel(f"Predicted (th={best_th:.2f})")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    for (i, j), val in np.ndenumerate(cm_best):
        ax.text(j, i, int(val), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_best_f1.png")
    plt.close(fig)

    # --- Heatmap view for threshold sweep ---
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
        heat_df = rows_df.melt(
            id_vars="threshold",
            value_vars=["precision", "recall", "f1", "accuracy"],
            var_name="metric",
            value_name="score"
        )
        pivot_df = heat_df.pivot(index="metric", columns="threshold", values="score")
        pivot_df_fmt = pivot_df.copy()
        pivot_df_fmt.columns = [f"{c:.2f}" for c in pivot_df.columns]

        sns.heatmap(pivot_df_fmt, annot=False, vmin=0, vmax=1, cmap="viridis",
                    cbar_kws={"label": "score"}, ax=ax)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=90, va="center", ha="center")
        fig.tight_layout()
        fig.savefig(out_dir / "threshold_sweep_plot.png")
        plt.close(fig)
    except Exception as e:
        (out_dir / "threshold_sweep_plot.log").write_text(f"heatmap skipped: {e}", encoding="utf-8")

    # --- Short summary markdown ---
    summary_md = f"""# Evaluation Summary
    - Accuracy (th=0.5): **{acc:.4f}**
    - Precision (th=0.5): **{prec:.4f}**
    - Recall (th=0.5): **{rec:.4f}**
    - F1 (th=0.5): **{f1:.4f}**
    - ROC AUC: **{roc_auc:.4f}**
    - PR AUC: **{auprc:.4f}**

    Best threshold by F1: **{best_th:.4f}**
    - Accuracy: **{acc_b:.4f}**, Precision: **{prec_b:.4f}**, Recall: **{rec_b:.4f}**, F1: **{f1_b:.4f}**

    See:
    - `confusion_matrix.png` (th=0.5)
    - `confusion_matrix_best_f1.png` (best F1 threshold)
    - `roc_curve.png`, `pr_curve.png`
    - `threshold_metrics_curve.png`
    - `threshold_sweep_plot.png`
    - `metrics.csv`, `threshold_sweep.csv`, `classification_report.md`
    """
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
