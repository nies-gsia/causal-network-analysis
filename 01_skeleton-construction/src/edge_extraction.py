# Build co-occurrence edges between nodes based on sentence-level occurrences.

from collections import defaultdict
from pathlib import Path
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


def _analyze_and_plot_edge_weights(df_edges: pd.DataFrame, output_dir: Path, filename_prefix: str = "edge_weight"):
    output_dir.mkdir(parents=True, exist_ok=True)

    if "weight" not in df_edges.columns or df_edges.empty:
        print("No data available for weight analysis ('weight' column missing or DataFrame is empty).")
        return None

    weights = df_edges["weight"].astype(int)
    N = len(weights)

    # Compute 99th percentile threshold (top 1%)
    # Sort weights in descending order and pick the ceil(0.01 * N)-th value (1-based indexing).
    k = max(1, math.ceil(0.01 * N))
    sorted_desc = weights.sort_values(ascending=False).reset_index(drop=True)
    threshold_weight = int(sorted_desc.iloc[k - 1])

    # Plot: Histogram of weights
    plt.figure(figsize=(8, 5))
    # Use a reasonable bin count based on sample size (sqrt rule bounded to [10, 50])
    bin_count = min(50, max(10, int(N ** 0.5)))
    plt.hist(weights, bins=bin_count, color="#4C78A8", alpha=0.85, edgecolor="white")
    plt.axvline(threshold_weight, color="#E45756", linestyle="--", linewidth=2, label=f"Top 1% threshold = {threshold_weight}")
    plt.title("Distribution of Edge Weights (Histogram)")
    plt.xlabel("Weight")
    plt.ylabel("Frequency")
    plt.yscale("log")
    plt.legend()
    hist_path = output_dir / f"{filename_prefix}_hist.png"
    plt.tight_layout()
    plt.savefig(hist_path, dpi=300)
    plt.close()

    print(f"[Saved] Histogram: {hist_path}")
    # print(f"[Recommendation] Minimal weight for top 1% (99th percentile): {threshold_weight}")
    # print(f"[Config suggestion] Consider setting config.MIN_EDGE_WEIGHT = {threshold_weight}")

    # Plot percent vs threshold and mark ~26 as elbow
    _plot_percent_vs_weight_threshold(
        weights=weights,
        output_dir=output_dir,
        filename_prefix=f"{filename_prefix}_percent_vs_threshold",
        mark_weight=26,
        show_curvature=True
    )

    return threshold_weight



def _compute_weight_threshold_for_percent(sorted_desc: pd.Series, percent: float) -> int:
    """
    Given sorted_desc (descending weights), compute the weight threshold for top `percent`%.
    percent: (0, 100], e.g., 5.0 means top 5%.
    Returns the integer threshold weight (k-th largest value).
    """
    N = len(sorted_desc)
    k = max(1, math.ceil((percent / 100.0) * N))
    return int(sorted_desc.iloc[k - 1])


def _plot_percent_vs_weight_threshold(
    weights: pd.Series,
    output_dir: Path,
    filename_prefix: str = "percent_vs_weight_threshold",
    mark_weight: int = 26, 
    show_curvature: bool = True
):
    """
    Plot the relationship between retained top-% (x) and the threshold weight (y).
    - Fine step: 1% increments from 1% to 5%
    - Coarse step: larger increments after 5% to 100%
    - Annotate the point nearest to threshold_weight == mark_weight
    - Optionally show discrete curvature (second differences) and highlight max-curvature (elbow) point
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare descending sorted weights once
    sorted_desc = weights.sort_values(ascending=False).reset_index(drop=True)

    # Percent steps: fine to 5%, then coarse
    fine_steps = [1, 2, 3, 4, 5]   # 1, 2, 3, 4, 5
    coarse_steps = [7, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 100]
    percent_list = [float(p) for p in (fine_steps + coarse_steps)]

    thresholds = []
    for p in percent_list:
        t = _compute_weight_threshold_for_percent(sorted_desc, p)
        thresholds.append(t)

    # Find nearest point to the desired mark_weight (e.g., 26)
    diffs = [abs(t - mark_weight) for t in thresholds]
    idx_near = int(diffs.index(min(diffs)))
    p_near = percent_list[idx_near]
    t_near = thresholds[idx_near]

    # Main plot: retention ratio vs threshold weight
    plt.figure(figsize=(8, 5))
    plt.plot(percent_list, thresholds, marker="o", color="#4C78A8", linewidth=2, label="Threshold (weight)")
    plt.axhline(mark_weight, color="#E45756", linestyle="--", linewidth=1.5, label=f"Reference ≈ {mark_weight}")
    plt.axvline(p_near, color="#E45756", linestyle=":", linewidth=1.5)
    plt.scatter([p_near], [t_near], color="#E45756", s=60, zorder=5)

    # Relationship between retention ratio (top %) and threshold weight
    plt.xlabel("Retention ratio (top %)")
    plt.ylabel("Threshold (weight)")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")

    out_path = output_dir / f"{filename_prefix}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"[Saved] Percent vs threshold-weight plot: {out_path}")
    print(f"Nearest to threshold_weight={mark_weight}: top {p_near}% → threshold {t_near}")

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

        # Select the point on the nearest threshold plot from the midpoint index of second_deriv.
        # x_mid2 is the midpoint of the i→i+2 segment in percent_list. Use i+1 as the corresponding representative point.
        # i is the midpoint index in first_deriv (0..len(percent_list)-3)
        i = idx_max_curv + 1  # The center point (i+1) is adopted as the representative point.
        if 0 <= i < len(percent_list):
            y_elbow = thresholds[i]
        else:
            # Fallback: Choose the y corresponding to the closest x.
            i = int(np.argmin(np.abs(x - x_elbow)))
            y_elbow = thresholds[i]

        # Overlay elbow highlight on the main curve
        # Retention ratio vs threshold with elbow point (max second difference)
        plt.figure(figsize=(8, 5))
        plt.plot(percent_list, thresholds, marker="o", color="#4C78A8", linewidth=2, label="Threshold (weight)")
        plt.scatter([x_elbow], [y_elbow], color="red", s=80, zorder=6, label="Elbow (max curvature)")
        plt.axvline(x_elbow, color="red", linestyle=":", linewidth=1.5)
        plt.axhline(y_elbow, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
        plt.xlabel("Retention ratio (top %)")
        plt.ylabel("Threshold (weight)")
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
        # Elbow visualization via discrete second differences (reference)
        plt.figure(figsize=(8, 4))
        plt.plot(x_mid2, second_deriv, color="#72B7B2", linewidth=2)
        plt.axvline(x_elbow, color="red", linestyle=":", linewidth=1.2, label="Elbow (max curvature)")
        plt.xlabel("Retention ratio (top %) (midpoint)")
        plt.ylabel("Second differences (relative curvature)")
        plt.grid(True, alpha=0.25)
        curv_path = output_dir / f"{filename_prefix}_curvature.png"
        plt.tight_layout()
        plt.savefig(curv_path, dpi=300)
        plt.close()
        print(f"[Saved] Curvature (second-difference) plot: {curv_path}")


def build_cooccurrence_edges(occurrences_path, node_list_path, output_path):
    """
    Build co-occurrence edges based on node occurrences in the same sentence.
    Two nodes are connected if they appear in the same sentence.
    The edge is undirected, and we store it as (source_node_id, target_node_id)
    where source_node_id < target_node_id (lexicographic order implied by sorted IDs).
    Output CSV columns:
        source_node_id
        target_node_id
        source_surface_text
        target_surface_text
        weight
        doc_freq
    """
    occurrences_path = Path(occurrences_path)
    node_list_path = Path(node_list_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Node occurrences
    df_occ = pd.read_csv(occurrences_path)

    # Node list (for surface_text, label)
    df_nodes = pd.read_csv(node_list_path)
    # Use node_list.csv "label" column as surface_text
    node_label_map = df_nodes.set_index("node_id")["label"].to_dict()

    # Group occurrences by sentence
    sent_groups = df_occ.groupby("sent_id")

    edge_counts = defaultdict(int)
    edge_docs = defaultdict(set)

    for sent_id, group in sent_groups:
        doc_id = group["doc_id"].iloc[0]
        # Unique node IDs in the sentence, sorted to ensure (a, b) with a < b
        nodes = sorted(set(group["node_id"].tolist()))
        n = len(nodes)
        if n < 2:
            continue

        # Build undirected pairs
        for i in range(n):
            for j in range(i + 1, n):
                a = nodes[i]
                b = nodes[j]
                key = (a, b)
                edge_counts[key] += 1
                edge_docs[key].add(doc_id)

    rows = []
    for (a, b), w in edge_counts.items():
        source_label = node_label_map.get(a, str(a))
        target_label = node_label_map.get(b, str(b))
        rows.append(
            {
                "source_node_id": a,
                "target_node_id": b,
                "source_surface_text": source_label,
                "target_surface_text": target_label,
                "weight": w,
                "doc_freq": len(edge_docs[(a, b)]),
            }
        )

    out_df = pd.DataFrame(rows)
    # Before MIN_EDGE_WEIGHT filter
    out_df = out_df.sort_values("weight", ascending=False)
    print("Edge list length (before weight filter):", len(out_df))
    print("Node count (before weight filter):", pd.concat([out_df["source_surface_text"], out_df["target_surface_text"]]).nunique())
    df_before = pd.DataFrame({"nodes": pd.concat([out_df["source_surface_text"], out_df["target_surface_text"]]).drop_duplicates()})
    df_before.to_csv("../outputs/nodes/node_list_before_thresholding.csv", index=False)

    # Analyze distribution and compute 99th percentile threshold
    suggested_threshold = _analyze_and_plot_edge_weights(
        df_edges=out_df,
        output_dir=output_path.parent,
        filename_prefix="edge_weight_distribution"
    )
    if suggested_threshold is not None:
        print(f"(Info) Current config.MIN_EDGE_WEIGHT = {getattr(config, 'MIN_EDGE_WEIGHT', None)}")
        print(f"(Top-1% rule) Setting MIN_EDGE_WEIGHT to {suggested_threshold} will retain approximately the top 1% edges.")

    important_nodes = ["crop loss", "crop production", "crop yield", "economic activity", "economic growth",\
     "inequity", "labour productivity", "malnutrition", "refugee", "undernutrition"]
    rescue_nodes = ["air conditioning", "pesticide", "resilient infrastructure", "livestock production", "energy demand", "social vulnerability", "vector-borne diseas"]
    # After MIN_EDGE_WEIGHT filter
    # - weight >= config.MIN_EDGE_WEIGHT
    #   OR
    # - (contains important node) AND (weight >= 5)
    out_df = out_df[
        (out_df["weight"] >= config.MIN_EDGE_WEIGHT)
        | (
            (
                out_df["source_surface_text"].isin(important_nodes)
                | out_df["target_surface_text"].isin(important_nodes)
            )
            & (out_df["weight"] >= 10)
        )
        | (
            (
                out_df["source_surface_text"].isin(rescue_nodes)
                | out_df["target_surface_text"].isin(rescue_nodes)
            )
            & (out_df["weight"] >= 3)
        )
    ]

    print("Edge list length (after weight filter):", len(out_df))
    print("Node count (after weight filter):", pd.concat([out_df["source_surface_text"], out_df["target_surface_text"]]).nunique())
    df_after = pd.DataFrame({"nodes": pd.concat([out_df["source_surface_text"], out_df["target_surface_text"]]).drop_duplicates()})
    df_after.to_csv("../outputs/nodes/node_list_after_thresholding.csv", index=False)

    diff = df_before[~df_before["nodes"].isin(df_after["nodes"])].reset_index(drop=True)
    diff.to_csv("../outputs/nodes/node_list_difference.csv", index=False)

    # Save filtered edge list to CSV
    out_df.to_csv(output_path, index=False)
    print(f"Saved co-occurrence edges to {output_path}")


if __name__ == "__main__":
    build_cooccurrence_edges()
