# Merging old node labels to a canonical node label (e.g., flood, flooding, floods --> flood) and removing self loop
from pathlib import Path

import pandas as pd


def normalize_label(text):
    """
    Normalize label for matching.
    - convert to string
    - lowercase
    - strip leading and trailing whitespace
    """
    if not isinstance(text, str):
        text = str(text)
    return text.strip().lower()


def load_mapping(mapping_path):
    """
    Load Excel mapping file.
    The mapping file must have these columns:
      - old_label
      - canonical_label
    Matching is done on normalized labels (lowercased, stripped).
    """
    mapping_path = Path(mapping_path)
    df_map = pd.read_excel(mapping_path)

    required_cols = ["old_label", "canonical_label"]
    for col in required_cols:
        if col not in df_map.columns:
            raise ValueError(
                f"Mapping file must contain column '{col}'. "
                f"Found columns: {list(df_map.columns)}"
            )

    # Drop rows with missing labels
    df_map = df_map.dropna(subset=["old_label", "canonical_label"]).copy()

    # Normalize labels for matching
    df_map["old_key"] = df_map["old_label"].apply(normalize_label)
    df_map["canonical_label"] = df_map["canonical_label"].astype(str).str.strip()

    # Build mapping dict: old_key -> canonical_label
    label_map = {}
    for _, row in df_map.iterrows():
        old_key = row["old_key"]
        canon = row["canonical_label"]
        # If there are duplicates, the last one will overwrite
        label_map[old_key] = canon

    return label_map


def merge_node_list(node_path, label_map, out_node_path):
    """
    Merge node_list.csv using label-based mapping.

    node_path: path to original node_list.csv
    label_map: dict from normalized old_label -> canonical_label
    out_node_path: path to save merged node list csv

    Steps:
      - Normalize each node's label and map it to canonical_label if in label_map.
      - Group rows by canonical_label.
      - Aggregate:
          * node_id: assign new stable IDs after grouping
          * label: canonical_label
          * numeric columns: sum
          * raw_variants: union of all variants
          * other columns: most frequent (mode) or first non-null
    """
    node_path = Path(node_path)
    out_node_path = Path(out_node_path)
    out_node_path.parent.mkdir(parents=True, exist_ok=True)

    node_df = pd.read_csv(node_path)

    if "label" not in node_df.columns:
        raise ValueError("node_list must contain 'label' column.")

    # Create canonical_label for each node
    def to_canonical_label(lbl):
        key = normalize_label(lbl)
        if key in label_map:
            return label_map[key]
        else:
            # if not in mapping, keep original label (stripped)
            return str(lbl).strip()

    node_df["canonical_label"] = node_df["label"].apply(to_canonical_label)

    merged_rows = []

    # Group by canonical_label
    for canon_label, group in node_df.groupby("canonical_label"):
        row_out = {}

        # Temporary label; node_id will be assigned later
        row_out["label"] = canon_label

        # Aggregate columns
        for col in group.columns:
            if col in ["node_id", "canonical_label", "label"]:
                continue

            series = group[col]

            if col == "raw_variants":
                # Collect all variants into a set
                values = set()
                for v in series.dropna():
                    for part in str(v).split(";"):
                        p = part.strip()
                        if p:
                            values.add(p)
                row_out[col] = ";".join(sorted(values)) if values else ""

            elif pd.api.types.is_numeric_dtype(series):
                # Sum numeric columns
                row_out[col] = series.sum(skipna=True)

            else:
                # For non-numeric, use the most frequent value if possible,
                # otherwise the first non-null value
                mode = series.mode(dropna=True)
                if not mode.empty:
                    row_out[col] = mode.iloc[0]
                else:
                    non_null = series.dropna()
                    if not non_null.empty:
                        row_out[col] = non_null.iloc[0]
                    else:
                        row_out[col] = None

        merged_rows.append(row_out)

    merged_df = pd.DataFrame(merged_rows)

    # Sort by label for stable ordering
    merged_df = merged_df.sort_values("label").reset_index(drop=True)

    # Assign new node_id based on order (1, 2, 3, ...)
    merged_df.insert(0, "node_id", range(1, len(merged_df) + 1))

    merged_df.to_csv(out_node_path, index=False)
    print(f"Saved merged node list to {out_node_path}")

    # Build label -> node_id mapping for later use in edges
    label_to_id = {}
    for _, row in merged_df.iterrows():
        nid = row["node_id"]
        lab = row["label"]
        label_to_id[lab] = nid

    return merged_df, label_to_id



from pathlib import Path
import pandas as pd

def merge_edge_list(
    edge_path,
    label_map,
    label_to_id,
    out_edge_path,
    drop_self_loops=True,
    banned_names=None,
    bidirectional_policy="keep_min",  # "keep_min" | "keep_max" | "drop_both" | None
):
    """
    Merge edge list (edge_cooccurrence.csv) using label-based mapping.

    Parameters
    ----------
    edge_path : str or Path
        Path to original edge_cooccurrence.csv
    label_map : dict
        Dict from normalized old_label -> canonical_label
    label_to_id : dict
        Dict from canonical_label -> new node_id
    out_edge_path : str or Path
        Path to save merged edge list csv
    drop_self_loops : bool, default True
        If True, drop edges where source_node_id == target_node_id
    banned_names : list[str] or None, default None
        List of names/labels to remove if they appear as source or target labels.
        Matching is performed on normalized labels (lowercase, stripped) AFTER
        canonicalization. If we need pre-canonicalization matching, adapt the filter
        to use source_surface_text/target_surface_text instead.
    bidirectional_policy : {"keep_min", "keep_max", "drop_both", None}, default "keep_min"
        Policy for handling bidirectional loops (a->b and b->a both exist):
        - "keep_min": normalize direction to (min_id -> max_id) and aggregate
        - "keep_max": normalize direction to (max_id -> min_id) and aggregate
        - "drop_both": drop all edges for undirected pairs that have both directions
        - None: do not perform special handling for bidirectional edges

    Behavior
    --------
    Steps:
      - Read edge CSV.
      - Validate required columns.
      - Canonicalize source/target labels using label_map.
      - Map canonical labels to node_ids via label_to_id.
      - Drop rows that cannot be mapped.
      - Optionally drop self-loops.
      - Remove edges whose source/target labels match any banned_names.
      - Handle bidirectional loops based on bidirectional_policy.
      - Group by (source_node_id, target_node_id) and aggregate numeric columns (sum), non-numeric columns take first non-null.
      - Save result to CSV.
    """
    edge_path = Path(edge_path)
    out_edge_path = Path(out_edge_path)
    out_edge_path.parent.mkdir(parents=True, exist_ok=True)

    edge_df = pd.read_csv(edge_path)

    required_cols = ["source_surface_text", "target_surface_text"]
    for col in required_cols:
        if col not in edge_df.columns:
            raise ValueError(
                f"edge list must contain '{col}' column. "
                f"Found columns: {list(edge_df.columns)}"
            )

    # Helper: raw label -> canonical_label
    def to_canonical_label(lbl):
        key = normalize_label(lbl)
        if key in label_map:
            return label_map[key]
        else:
            return str(lbl).strip()

    # Compute canonical labels for each side
    edge_df["canonical_source_label"] = edge_df["source_surface_text"].apply(to_canonical_label)
    edge_df["canonical_target_label"] = edge_df["target_surface_text"].apply(to_canonical_label)

    # Map canonical labels to node ids
    def label_to_node_id_func(lbl):
        if lbl in label_to_id:
            return label_to_id[lbl]
        else:
            # If label missing in nodes, put None -> drop later
            return None

    edge_df["source_node_id"] = edge_df["canonical_source_label"].apply(label_to_node_id_func)
    edge_df["target_node_id"] = edge_df["canonical_target_label"].apply(label_to_node_id_func)

    # Drop edges where we could not map to node ids
    before = len(edge_df)
    edge_df = edge_df.dropna(subset=["source_node_id", "target_node_id"]).copy()
    after = len(edge_df)
    if before != after:
        print(f"Dropped {before - after} edges with unknown labels.")

    # Drop self loops
    if drop_self_loops:
        before = len(edge_df)
        edge_df = edge_df[edge_df["source_node_id"] != edge_df["target_node_id"]].copy()
        after = len(edge_df)
        if before != after:
            print(f"Dropped {before - after} self-loop edges.")

    # Normalize banned names once (canonicalized comparison)
    banned_set = set()
    if banned_names:
        banned_set = {normalize_label(n) for n in banned_names if n is not None and str(n).strip() != ""}

    # Remove edges that contain any banned name in source or target (after canonicalization)
    if banned_set:
        before = len(edge_df)
        edge_df = edge_df[
            ~edge_df["canonical_source_label"].apply(lambda x: normalize_label(x) in banned_set)
            & ~edge_df["canonical_target_label"].apply(lambda x: normalize_label(x) in banned_set)
        ].copy()
        after = len(edge_df)
        if before != after:
            print(f"Dropped {before - after} edges due to banned names.")

    # ---- Handle bidirectional loops according to policy (before aggregation)
    if bidirectional_policy in ("keep_min", "keep_max", "drop_both"):
        # Add undirected key for pair detection
        def undirected_key(row):
            a = int(row["source_node_id"])
            b = int(row["target_node_id"])
            return (min(a, b), max(a, b))

        edge_df["__undir_key__"] = edge_df.apply(undirected_key, axis=1)

        if bidirectional_policy in ("keep_min", "keep_max"):
            # Normalize orientation to keep only one direction per undirected pair
            def orient(row):
                sid = int(row["source_node_id"])
                tid = int(row["target_node_id"])
                if bidirectional_policy == "keep_min":
                    # small_id -> large_id
                    s, t = sid, tid
                    if sid > tid:
                        s, t = tid, sid
                        src_label = row["canonical_target_label"]
                        tgt_label = row["canonical_source_label"]
                    else:
                        src_label = row["canonical_source_label"]
                        tgt_label = row["canonical_target_label"]
                    return pd.Series({
                        "source_node_id": s,
                        "target_node_id": t,
                        "canonical_source_label": src_label,
                        "canonical_target_label": tgt_label,
                    })
                else:  # keep_max
                    # large_id -> small_id
                    s, t = sid, tid
                    if sid < tid:
                        s, t = tid, sid
                        src_label = row["canonical_target_label"]
                        tgt_label = row["canonical_source_label"]
                    else:
                        src_label = row["canonical_source_label"]
                        tgt_label = row["canonical_target_label"]
                    return pd.Series({
                        "source_node_id": s,
                        "target_node_id": t,
                        "canonical_source_label": src_label,
                        "canonical_target_label": tgt_label,
                    })

            orient_df = edge_df.apply(orient, axis=1)
            edge_df[["source_node_id", "target_node_id", "canonical_source_label", "canonical_target_label"]] = orient_df
            print(f"Bidirectional loops normalized with policy '{bidirectional_policy}'.")            
            before = len(edge_df)
            edge_df = edge_df.drop_duplicates(subset=["source_node_id", "target_node_id"], keep="first")
            after = len(edge_df)
            print(f"Dropped {before - after} edges due to bidirectional normalization (keep_min).")

        elif bidirectional_policy == "drop_both":
            # Identify undirected pairs that have both directions and drop them
            def dir_tuple_iterrows(g):
                # set of (source, target) tuples for this undirected key
                return {(int(r["source_node_id"]), int(r["target_node_id"])) for _, r in g.iterrows()}

            counts = edge_df.groupby("__undir_key__")[["source_node_id", "target_node_id"]].apply(dir_tuple_iterrows)
            bad_keys = set()
            for k, dirs in counts.items():
                # if both (a,b) and (b,a) present, mark as bad
                if len(dirs) >= 2 and any((b, a) in dirs for (a, b) in dirs):
                    bad_keys.add(k)

            before = len(edge_df)
            edge_df = edge_df[~edge_df["__undir_key__"].isin(bad_keys)].copy()
            after = len(edge_df)
            print(f"Dropped {before - after} edges due to bidirectional loops (drop_both).")

        # Remove helper column
        edge_df = edge_df.drop(columns=["__undir_key__"])

    # ---- Aggregate edges with the same (source_node_id, target_node_id)
    group_cols = ["source_node_id", "target_node_id"]
    merged_edges_rows = []

    for (sid, tid), group in edge_df.groupby(group_cols):
        row = {
            "source_node_id": int(sid),
            "target_node_id": int(tid),
            # Use canonical labels as surface text (take first from group to keep consistent)
            "source_surface_text": group["canonical_source_label"].iloc[0],
            "target_surface_text": group["canonical_target_label"].iloc[0],
        }

        for col in group.columns:
            if col in group_cols:
                continue
            if col in [
                "source_surface_text",
                "target_surface_text",
                "canonical_source_label",
                "canonical_target_label",
            ]:
                continue
            if col.startswith("__"):  # skip any helper columns
                continue

            series = group[col]

            if pd.api.types.is_numeric_dtype(series):
                # Sum numeric columns like weight, doc_freq, cooccurrence_count
                row[col] = series.sum(skipna=True)
            else:
                # Take the first non-null value
                non_null = series.dropna()
                if not non_null.empty:
                    row[col] = non_null.iloc[0]
                else:
                    row[col] = None

        merged_edges_rows.append(row)

    merged_edges = pd.DataFrame(merged_edges_rows)

    # Reorder columns for readability
    cols = ["source_node_id", "target_node_id", "source_surface_text", "target_surface_text"]
    other_cols = [c for c in merged_edges.columns if c not in cols]
    merged_edges = merged_edges[cols + other_cols]

    merged_edges.to_csv(out_edge_path, index=False)
    print(f"Saved merged edge list to {out_edge_path}")


def merge_nodes_and_edges(node_path, edge_path, mapping_path, out_node_path, out_edge_path, drop_self_loops, banned_names, bidirectional_policy):
    """
    Convenience function to merge both nodes and edges using label-based mapping.
    - Reads mapping (old_label -> canonical_label)
    - Merges node list (grouped by canonical_label)
    - Merges edge list using canonical labels and new node_ids
    """
    # Load label-based mapping
    label_map = load_mapping(mapping_path)
    print(f"Loaded mapping from {mapping_path}, rows: {len(label_map)}")

    # Merge nodes and build label -> new node_id mapping
    merged_nodes, label_to_id = merge_node_list(node_path, label_map, out_node_path)

    # Merge edges using canonical labels and new node_ids
    merge_edge_list(edge_path, label_map, label_to_id, out_edge_path, drop_self_loops=drop_self_loops, banned_names=banned_names, bidirectional_policy=bidirectional_policy)


if __name__ == "__main__":
    merge_nodes_and_edges()
