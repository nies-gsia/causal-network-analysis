
# Group raw candidate phrases and attach sample context.

import json
from pathlib import Path
import csv
import math
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 16 
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['axes.titlesize'] = 20 
plt.rcParams['xtick.labelsize'] = 14 
plt.rcParams['ytick.labelsize'] = 14 
plt.rcParams['legend.fontsize'] = 14 

from . import config


def load_chunk_text_map(chunks_path):
    """
    Load chunk_id -> text map from chunks JSONL.
    """
    chunks_path = Path(chunks_path)

    chunk_text = {}
    with chunks_path.open("r", encoding="utf-8") as f_in:
        for line in f_in:
            rec = json.loads(line)
            chunk_text[rec["chunk_id"]] = rec["text"]
    return chunk_text


def _analyze_and_plot_total_occurrences(df_candidates: pd.DataFrame, output_dir: Path, filename_prefix: str = "total_occurrences"):
    output_dir.mkdir(parents=True, exist_ok=True)

    if "total_occurrences" not in df_candidates.columns or df_candidates.empty:
        print("No data available for occurrence analysis ('total_occurrences' missing or DataFrame is empty).")
        return None

    occ = df_candidates["total_occurrences"].astype(int)
    N = len(occ)

    # Compute 99th percentile threshold (top 1%)
    # Sort descending and pick the ceil(0.01 * N)-th value (1-based indexing).
    k = max(1, math.ceil(0.01 * N)) 
    sorted_desc = occ.sort_values(ascending=False).reset_index(drop=True)
    threshold_occ = int(sorted_desc.iloc[k - 1])

    # Plot: Histogram of total_occurrences
    plt.figure(figsize=(8, 5))
    bin_count = min(50, max(10, int(N ** 0.5)))  # sqrt rule bounded to [10, 50]
    plt.hist(occ, bins=bin_count, color="#4C78A8", alpha=0.85, edgecolor="white")
    plt.axvline(threshold_occ, color="#E45756", linestyle="--", linewidth=2, label=f"Top 1% threshold = {threshold_occ}")
    plt.title("Distribution of Total Occurrences (Histogram)")
    plt.xlabel("Total occurrences")
    plt.ylabel("Frequency")
    plt.yscale("log")
    plt.legend()
    hist_path = output_dir / f"{filename_prefix}_hist.png"
    plt.tight_layout()
    plt.savefig(hist_path, dpi=300)
    plt.close()

    print(f"[Saved] Histogram: {hist_path}")
    # print(f"[Recommendation] Minimal total_occurrences for top 1% (99th percentile): {threshold_occ}")
    # print(f"[Config suggestion] Consider setting config.MIN_OCCURRENCE = {threshold_occ}")

    # Plot percent vs threshold and mark 18 as elbow
    _plot_percent_vs_threshold(
        occ=occ,
        output_dir=output_dir,
        filename_prefix=f"{filename_prefix}_percent_vs_threshold",
        mark_occ=18,
        show_curvature=True
    )

    return threshold_occ


def _compute_threshold_for_percent(sorted_desc: pd.Series, percent: float) -> int:
    """
    Given sorted_desc (descending), compute the occurrence threshold for top `percent`%.
    percent: (0, 100], e.g., 1.0 means top 1%.
    Returns the integer threshold occurrence (k-th largest value).
    """
    N = len(sorted_desc)
    k = max(1, math.ceil((percent / 100.0) * N))
    return int(sorted_desc.iloc[k - 1])



def _plot_percent_vs_threshold(
    occ: pd.Series,
    output_dir: Path,
    filename_prefix: str = "percent_vs_threshold",
    mark_occ: int = 18,
    show_curvature: bool = True
):
    """
    Plot the relationship between retained top-% (x) and the threshold occurrence (y).
    - Annotate the point nearest to threshold_occ == mark_occ (reference line)
    - Automatically highlight the elbow point where the discrete second difference is maximal
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare descending sorted occurrences only once
    sorted_desc = occ.sort_values(ascending=False).reset_index(drop=True)

    # Percent steps: fine to 5%, then coarse
    percent_list = [1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 100]

    thresholds = []
    for p in percent_list:
        t = _compute_threshold_for_percent(sorted_desc, p)
        thresholds.append(t)

    # Reference: point nearest to the desired mark_occ (e.g., 18)
    diffs = [abs(t - mark_occ) for t in thresholds]
    idx_near = int(diffs.index(min(diffs)))
    p_near = percent_list[idx_near]
    t_near = thresholds[idx_near]

    # Main plot: retention ratio vs threshold occurrence
    plt.figure(figsize=(8, 5))
    plt.plot(percent_list, thresholds, marker="o", color="#4C78A8", linewidth=2, label="Threshold (occurrence)")
    plt.axhline(mark_occ, color="#E45756", linestyle="--", linewidth=1.5, label=f"Reference ≈ {mark_occ}")
    plt.axvline(p_near, color="#E45756", linestyle=":", linewidth=1.5)
    plt.scatter([p_near], [t_near], color="#E45756", s=60, zorder=5)

    plt.title("Retention ratio (top %) vs. Threshold (total occurrences)")
    plt.xlabel("Retention ratio (top %)")
    plt.ylabel("Threshold (total occurrences)")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")

    out_path = output_dir / f"{filename_prefix}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"[Saved] Percent vs threshold plot: {out_path}")
    print(f"Nearest to threshold_occ={mark_occ}: top {p_near}% → threshold {t_near}")

    # Curvature plot & elbow highlighting
    if show_curvature and len(thresholds) >= 5:
        import numpy as np

        x = np.array(percent_list, dtype=float)
        y = np.array(thresholds, dtype=float)

        # Variable spacing finite differences
        dy = np.diff(y)
        dx = np.diff(x)
        first_deriv = dy / dx
        d_first = np.diff(first_deriv)
        x_mid1 = (x[:-1] + x[1:]) / 2.0
        x_mid2 = (x_mid1[:-1] + x_mid1[1:]) / 2.0
        second_deriv = d_first / np.diff(x_mid1)

        # Elbow by max second difference
        idx_max_curv = int(np.argmax(second_deriv))
        x_elbow = float(x_mid2[idx_max_curv])

        # As the corresponding representative point, since the second-order difference lies at the midpoint between i and i+2, 
        # the middle point (i+1) is taken as the representative point on the threshold curve.
        i = idx_max_curv + 1
        if 0 <= i < len(percent_list):
            y_elbow = thresholds[i]
        else:
            # Fallback: Choose the y corresponding to the closest x.
            i = int(np.argmin(np.abs(x - x_elbow)))
            y_elbow = thresholds[i]

        # Overlay elbow highlight on the main curve
        # Retention ratio vs threshold with elbow point (max second difference)
        plt.figure(figsize=(8, 5))
        plt.plot(percent_list, thresholds, marker="o", color="#4C78A8", linewidth=2, label="Threshold (occurrence)")
        plt.scatter([x_elbow], [y_elbow], color="red", s=80, zorder=6, label="Elbow (max curvature)")
        plt.axvline(x_elbow, color="red", linestyle=":", linewidth=1.5)
        plt.axhline(y_elbow, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
        plt.xlabel("Retention ratio (top %)")
        plt.ylabel("Threshold (total occurrences)")
        plt.grid(True, alpha=0.25)
        plt.legend(loc="best")
        out2_path = output_dir / f"{filename_prefix}_with_elbow.png"
        plt.tight_layout()
        plt.savefig(out2_path, dpi=300)
        out2_path = output_dir / f"{filename_prefix}_with_elbow.svg"
        plt.tight_layout()
        plt.savefig(out2_path, dpi=300)
        plt.close()
        print(f"[Saved] Plot with elbow highlight: {out2_path}")
        print(f"Elbow (max second difference): approx top {x_elbow:.2f}% → threshold {y_elbow}")

        # Curvature plot
        plt.figure(figsize=(8, 4))
        plt.plot(x_mid2, second_deriv, color="#72B7B2", linewidth=2)
        plt.axvline(x_elbow, color="red", linestyle=":", linewidth=1.2, label="Elbow (max curvature)")
        plt.title("Visualization of elbow using discrete second differences (reference)")
        plt.xlabel("Retention ratio (top %) (midpoint)")
        plt.ylabel("Second differences (relative curvature metric)")
        plt.grid(True, alpha=0.25)
        curv_path = output_dir / f"{filename_prefix}_curvature.png"
        plt.tight_layout()
        plt.savefig(curv_path, dpi=300)
        plt.close()
        print(f"[Saved] Curvature (second-difference) plot: {curv_path}")


def group_candidates(input_path, chunks_path, output_path):
    """
    Group candidates by candidate_text.
    Compute total_occurrences, doc_freq, doc_ids, sample_context.
    Save as CSV: candidate_id, candidate_text, total_occurrences, doc_freq, doc_ids, sample_context
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    print("Number of candidate phrases: ", len(df))
    chunks_path = config.CHUNKS_PATH
    chunk_text_map = load_chunk_text_map(chunks_path)

    # Group by candidate_text
    grouped = df.groupby("candidate_text")

    rows = []
    for idx, (candidate_text, group) in enumerate(grouped):
        candidate_id = f"K{idx:04d}"  # Zero padding
        total_occurrences = len(group)
        doc_ids = sorted(set(group["doc_id"].tolist()))
        doc_freq = len(doc_ids)
        doc_ids_str = ";".join(doc_ids)

        # Take first chunk as sample context
        first_row = group.iloc[0]
        chunk_id = first_row["chunk_id"]
        sample_context = chunk_text_map.get(chunk_id, "")

        rows.append(
            {
                "candidate_id": candidate_id,
                "candidate_text": candidate_text,
                "total_occurrences": total_occurrences,
                "doc_freq": doc_freq,
                "doc_ids": doc_ids_str,
                "sample_context": sample_context,
            }
        )

    out_df = pd.DataFrame(rows)

    # Add flag column with default integer 0
    out_df["flag"] = 0
    # Sort by total occurrences
    out_df = out_df.sort_values("total_occurrences", ascending=False)

    # Analyze distribution and compute 99th percentile threshold (top 1%)
    suggested_threshold = _analyze_and_plot_total_occurrences(
        df_candidates=out_df,
        output_dir=output_path.parent,
        filename_prefix="total_occurrences_distribution"
    )
    if suggested_threshold is not None:
        print(f"(Info) Current config.MIN_OCCURRENCE = {getattr(config, 'MIN_OCCURRENCE', None)}")
        print(f"(Top-1% rule) Setting MIN_OCCURRENCE to {suggested_threshold} will retain approximately the top 1% candidates.")

    # Before filtering (filter: total occurrences)
    print("Number of unique candidate phrases (before MIN_OCCURRENCE filter):", len(out_df))

    # After filtering (filter: total occurrences)
    out_df = out_df[out_df["total_occurrences"] >= config.MIN_OCCURRENCE]
    print("Number of unique candidate phrases (after MIN_OCCURRENCE filter):", len(out_df))

    out_df.to_excel(
        output_path,
        index=False
    )
    print(f"Saved unique candidates to {output_path}")


if __name__ == "__main__":
    group_candidates()

