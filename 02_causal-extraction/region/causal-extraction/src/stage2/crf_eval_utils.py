"""
CRF evaluation utilities (seqeval) for BIO tagging with ClimateBERT embeddings.

Outputs:
- overall_metrics.csv (precision/recall/f1 at entity-level)
- classification_report.md (seqeval textual report)
- per_type_metrics.csv (per-entity counts and P/R/F1)
- f1_per_type.png (bar chart)
- confusion_matrix_tags.png (token-level confusion heatmap)
- summary.md (human-readable summary)

Assumes the dev/test BIO dataset has the fields: {"tokens": [...], "tags": [...]}
"""

from pathlib import Path
from typing import List, Tuple, Dict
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
import seaborn as sns

from seqeval.metrics import f1_score, precision_score, recall_score, classification_report
from seqeval.metrics.sequence_labeling import get_entities

from src.utils.io_utils import read_jsonl
from src.utils.logging_utils import log_info

# Import feature builders from Stage2 (same pipeline as training/inference)
from src.stage2.span_extraction_crf import _sent2features_with_bert

# Dataset building
def build_crf_dataset(jsonl_path: Path) -> Tuple[List[List[dict]], List[List[str]], int]:
    """
    Build features X and labels y from a BIO-tagged JSONL file:
    Each row: {"tokens": [...], "tags": [...]}
    Returns: X (list of feature sequences), y (list of tag sequences), skipped_count
    """
    rows = read_jsonl(jsonl_path)
    X, y = [], []
    skipped = 0
    for r in rows:
        tokens = r.get("tokens", [])
        tags = r.get("tags", [])
        if not tokens or not tags or len(tokens) != len(tags):
            skipped += 1
            continue
        feats, kept_tokens = _sent2features_with_bert(tokens)
        if len(kept_tokens) != len(tags):
            skipped += 1
            continue
        X.append(feats)
        y.append(tags)
    return X, y, skipped


# Entity-level per-type metrics via get_entities()
def compute_entity_metrics(y_true: List[List[str]], y_pred: List[List[str]]) -> pd.DataFrame:
    """
    Compute entity-level TP/FP/FN per type using BIO entities (exact match on type + span).
    Returns DataFrame with columns:
    ['type', 'tp', 'fp', 'fn', 'support_true', 'support_pred', 'precision', 'recall', 'f1']
    """
    type_counts: Dict[str, Dict[str, int]] = {}

    for yt, yp in zip(y_true, y_pred):
        true_ents = get_entities(yt)  # list of tuples: (type, start, end)
        pred_ents = get_entities(yp)

        # Map spans by type to sets for exact match
        true_by_type: Dict[str, set] = {}
        pred_by_type: Dict[str, set] = {}
        for t, s, e in true_ents:
            true_by_type.setdefault(t, set()).add((s, e))
        for t, s, e in pred_ents:
            pred_by_type.setdefault(t, set()).add((s, e))

        all_types = set(true_by_type) | set(pred_by_type)
        for t in all_types:
            T = true_by_type.get(t, set())
            P = pred_by_type.get(t, set())
            tp = len(T & P)
            fp = len(P - T)
            fn = len(T - P)
            d = type_counts.setdefault(t, {"tp": 0, "fp": 0, "fn": 0, "support_true": 0, "support_pred": 0})
            d["tp"] += tp
            d["fp"] += fp
            d["fn"] += fn
            d["support_true"] += len(T)
            d["support_pred"] += len(P)

    rows = []
    for t, d in type_counts.items():
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "type": t,
            "tp": tp, "fp": fp, "fn": fn,
            "support_true": d["support_true"], "support_pred": d["support_pred"],
            "precision": prec, "recall": rec, "f1": f1
        })
    df = pd.DataFrame(rows).sort_values(by=["f1", "support_true"], ascending=[False, False])
    return df


# Token-level confusion matrix (BIO tags)
def plot_confusion_matrix_tags(y_true: List[List[str]], y_pred: List[List[str]], out_path: Path, top_k: int = 15):
    """
    Flatten token tags to compute token-level confusion matrix.
    Shows top_k most frequent true labels to keep the matrix readable.
    """
    true_flat = [t for seq in y_true for t in seq]
    pred_flat = [p for seq in y_pred for p in seq]

    labels_sorted = pd.Series(true_flat).value_counts().index.tolist()
    labels = labels_sorted[:top_k]

    # Filter to top_k labels for both axes; others grouped as 'OTHER'
    def map_label(l):
        return l if l in labels else "OTHER"
    true_m = list(map(map_label, true_flat))
    pred_m = list(map(map_label, pred_flat))

    cm_df = pd.crosstab(pd.Series(true_m, name="True tag"), pd.Series(pred_m, name="Predicted tag"))

    plt.figure(figsize=(max(6, 0.5 * len(cm_df.columns)), max(6, 0.5 * len(cm_df.index))))
    sns.heatmap(cm_df, annot=False, cmap="Blues")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Per-type F1 bar chart
def plot_f1_per_type(per_type_df: pd.DataFrame, out_path: Path):
    df = per_type_df.copy()
    plt.figure(figsize=(10, 6))
    sns.barplot(x="f1", y="type", data=df, orient="h", palette="viridis")
    plt.xlabel("F1 score")
    plt.ylabel("Entity type")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Main evaluation entry
def evaluate_crf_on_dataset(crf_model_path: Path, dev_jsonl_path: Path, out_dir: Path) -> Dict:
    """
    Evaluate a saved CRF model on a dev/test BIO dataset and save figures/tables.

    Files written under out_dir:
      - overall_metrics.csv
      - classification_report.md
      - per_type_metrics.csv
      - f1_per_type.png
      - confusion_matrix_tags.png
      - summary.md
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load CRF
    import pickle
    with crf_model_path.open("rb") as f:
        crf = pickle.load(f)

    # Build dev features
    X_dev, y_dev, skipped = build_crf_dataset(dev_jsonl_path)
    if skipped:
        log_info(f"[CRF eval] skipped {skipped} dev rows due to mismatch.")

    # Predict
    y_pred = crf.predict(X_dev)

    # Overall entity-level metrics
    overall = {
        "precision": precision_score(y_dev, y_pred),
        "recall": recall_score(y_dev, y_pred),
        "f1": f1_score(y_dev, y_pred),
        "samples": len(y_dev)
    }
    pd.DataFrame([overall]).to_csv(out_dir / "overall_metrics.csv", index=False)

    # Classification report (text)
    cls_rep = classification_report(y_dev, y_pred, digits=4)
    (out_dir / "classification_report.md").write_text(f"```\n{cls_rep}\n```", encoding="utf-8")

    # Per-type metrics DataFrame
    per_type_df = compute_entity_metrics(y_dev, y_pred)
    per_type_df.to_csv(out_dir / "per_type_metrics.csv", index=False)

    # Plots
    plot_f1_per_type(per_type_df, out_dir / "f1_per_type.png")
    plot_confusion_matrix_tags(y_dev, y_pred, out_dir / "confusion_matrix_tags.png", top_k=15)

    # Summary markdown
    summary_md = (
        f"# CRF Evaluation Summary\n\n"
        f"- Samples: **{overall['samples']}**\n"
        f"- Precision: **{overall['precision']:.4f}**\n"
        f"- Recall: **{overall['recall']:.4f}**\n"
        f"- F1: **{overall['f1']:.4f}**\n\n"
        f"Outputs:\n"
        f"- `overall_metrics.csv`\n"
        f"- `classification_report.md`\n"
        f"- `per_type_metrics.csv`\n"
        f"- `f1_per_type.png`\n"
        f"- `confusion_matrix_tags.png`\n"
    )
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    log_info(f"[CRF eval] written results to: {out_dir}")
    return {"overall": overall, "per_type": per_type_df}
