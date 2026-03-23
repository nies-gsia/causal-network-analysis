import os
import re
import glob
import unicodedata
from typing import Tuple
import numpy as np
import pandas as pd

# Text normalization
def normalize_text(s: str) -> str:
    # Normalize text in a simple, consistent way: NFKC, lower, strip.
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    return s.strip().lower()

# Mapping: edges_C filename -> nodes_A filename
def map_edgesC_to_nodesA_path(edges_c_path: str, a_nodelists_dir: str, cfg) -> str:
    """
    Mapping rule:
      '.../edge_list_<CORE>_C.csv'  ->  '{a_nodelists_dir}/node_list_<CORE>.csv'
    Fallback: glob search 'node_list_<CORE>*.csv' if exact match not found.
    """
    if edges_c_path is None:
        raise ValueError("edges_c_path is None")
    if a_nodelists_dir is None:
        raise ValueError("a_nodelists_dir is None (check cfg.INPUT_A_NODELISTS_DIR)")

    base = os.path.basename(edges_c_path)
    stem, _ = os.path.splitext(base)

    # 1) Remove trailing '_C' only if present
    if stem.endswith("_C"):
        stem_noC = stem[:-2]
    else:
        stem_noC = stem

    # 2) Replace leading 'edge_list' with 'node_list'
    if stem_noC.startswith("edge_list"):
        core_part = "node_list" + stem_noC[len("edge_list"):]
    else:
        core_part = stem_noC.replace("edge_list", "node_list", 1)

    exact_name = f"{core_part}.csv"
    candidate = os.path.join(a_nodelists_dir, exact_name)

    print(f"[DEBUG] edges_c_base={base}")
    print(f"[DEBUG] stem_noC    ={stem_noC}")
    print(f"[DEBUG] nodes_A_try ={candidate}")

    if os.path.exists(candidate):
        return candidate

    pattern_glob = os.path.join(a_nodelists_dir, f"{core_part}*.csv")
    matches = sorted(glob.glob(pattern_glob))
    if matches:
        matches.sort(key=lambda p: len(os.path.basename(p)))
        print(f"[DEBUG] fallback glob matched: {os.path.basename(matches[0])}")
        return matches[0]

    available = sorted(glob.glob(os.path.join(a_nodelists_dir, "node_list_*.csv")))
    msg = (
        f"Node List A file not found.\n"
        f"Expected exact: {candidate}\n"
        f"Also tried glob: {pattern_glob}\n"
        f"Available candidates in '{a_nodelists_dir}' (up to 50):\n" +
        "\n".join(["  - " + os.path.basename(p) for p in available[:50]])
    )
    raise FileNotFoundError(msg)

# Build Node List C foundation from Edges C
def build_nodes_C_from_edges(edges_C_df: pd.DataFrame, source_col: str, target_col: str) -> pd.DataFrame:
    """
    Create Node List C base from edges_C (unique nodes from source/target).
    Adds join helper keys for A and B (key_A, key_B) using same normalization rule.
    """
    nodes = pd.Series(pd.concat([edges_C_df[source_col], edges_C_df[target_col]])).astype(str)
    nodes = nodes.drop_duplicates().reset_index(drop=True)
    df_nodes = pd.DataFrame({"node": nodes})

    df_nodes["key_A"] = df_nodes["node"].apply(normalize_text) # to match canonical_text
    df_nodes["key_B"] = df_nodes["node"].apply(normalize_text) # to match normalized_text
    return df_nodes

# Safe load and deduplicate by key
def load_nodes_A(nodes_a_path: str) -> pd.DataFrame:
    # Load Node List A (expects 'canonical_text') and deduplicate.
    df = pd.read_csv(nodes_a_path)
    df.columns = [c.strip() for c in df.columns]
    required = {"canonical_text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in A: {missing} from {nodes_a_path}")
    df = df.drop_duplicates(subset=["canonical_text"])
    return df

def load_nodes_B(nodes_b_path: str) -> pd.DataFrame:
    # Load Node List B (expects 'normalized_text', 'label') and deduplicate.
    df = pd.read_csv(nodes_b_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    required = {"normalized_text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in B: {missing} from {nodes_b_path}")
    df = df.drop_duplicates(subset=["normalized_text"])
    return df


def merge_nodes_C_with_A_B(
    nodes_C_base: pd.DataFrame,
    nodes_A: pd.DataFrame,
    nodes_B: pd.DataFrame,
    keep_helper_cols: bool = True
) -> pd.DataFrame:
    """
    Merge Node List C with A (by canonical_text) and then B (by normalized_text).
    Ensure node_category is fully populated: B priority, then A, then fallbacks.
    Also add node_category_conflict flag (A vs B disagreement).
    """

    # Pre-rename to avoid suffix collisions completely
    A = nodes_A.copy()
    B = nodes_B.copy()

    # Rename A-side node_category -> node_category_A (if exists)
    if "node_category" in A.columns and "node_category_A" not in A.columns:
        A = A.rename(columns={"node_category": "node_category_A"})

    # Rename B-side node_category -> node_category_B (if exists)
    if "node_category" in B.columns and "node_category_B" not in B.columns:
        B = B.rename(columns={"node_category": "node_category_B"})

    # normalized key
    A["_key_A"] = A["canonical_text"].astype(str).apply(normalize_text)
    B["_key_B"] = B["normalized_text"].astype(str).apply(normalize_text)

    # drop duplicates
    A = A.drop_duplicates(subset=["_key_A"])
    B = B.drop_duplicates(subset=["_key_B"])

    # 1) Merge A -> C (left join)
    df = nodes_C_base.merge(
        A,
        left_on="key_A",
        right_on="_key_A",
        how="left"
    )

    # Ensure node_category_A exists (even if A didn't have it)
    if "node_category_A" not in df.columns:
        df["node_category_A"] = np.nan

    # 2) Merge B -> (C+A) (left join)
    df = df.merge(
        B,
        left_on="key_B",
        right_on="_key_B",
        how="left"
    )

    # Ensure node_category_B exists (even if B didn't have it)
    if "node_category_B" not in df.columns:
        df["node_category_B"] = np.nan

    # 3) Compose final node_category with B priority
    df["node_category"] = df["node_category_B"].combine_first(df["node_category_A"])


    # 4) Fallback 1: Match B by 'label' (node equals B label)
    if "label" in B.columns and "node_category_B" in B.columns:
        b_label_map = (
            B[["label", "node_category_B"]]
            .dropna(subset=["label"])
            .copy()
        )
        b_label_map["label_norm"] = b_label_map["label"].astype(str).apply(normalize_text)
        b_label_map = b_label_map.drop_duplicates(subset=["label_norm"])
        label_to_cat = dict(zip(b_label_map["label_norm"], b_label_map["node_category_B"]))

        mask_b_nan = df["node_category_B"].isna()
        df.loc[mask_b_nan, "node_category_B"] = df.loc[mask_b_nan, "key_B"].map(label_to_cat)
        df["node_category"] = df["node_category_B"].combine_first(df["node_category_A"])

    # 4b) Fallback: Match B by raw_variants
    if "raw_variants" in B.columns and "node_category_B" in B.columns:
        vv = B[["raw_variants", "node_category_B"]].dropna(subset=["raw_variants"]).copy()
        vv["raw_variants"] = vv["raw_variants"].astype(str)
        vv = vv.assign(v=vv["raw_variants"].str.split(";")).explode("v")
        vv["v_norm"] = vv["v"].astype(str).apply(normalize_text)
        vv = vv.drop_duplicates(subset=["v_norm"])
        var_to_cat = dict(zip(vv["v_norm"], vv["node_category_B"]))

        mask_b_nan = df["node_category_B"].isna()
        df.loc[mask_b_nan, "node_category_B"] = df.loc[mask_b_nan, "key_B"].map(var_to_cat)

        df["node_category"] = df["node_category_B"].combine_first(df["node_category_A"])

    # 5) Fallback 2: Match A by aliases
    # Note: A's category column is node_category_A now (renamed)
    if "aliases" in A.columns:
        # If A doesn't have node_category_A, alias fallback cannot provide category
        if "node_category_A" in A.columns:
            alias_df = A[["canonical_text", "aliases", "node_category_A"]].copy()
            alias_df = alias_df.dropna(subset=["aliases"])
            alias_df["aliases"] = alias_df["aliases"].astype(str)
            alias_df = alias_df.assign(alias=alias_df["aliases"].str.split("|")).explode("alias")
            alias_df["alias_norm"] = alias_df["alias"].astype(str).apply(normalize_text)
            alias_df = alias_df.drop_duplicates(subset=["alias_norm"])
            alias_to_cat = dict(zip(alias_df["alias_norm"], alias_df["node_category_A"]))

            mask_nan = df["node_category"].isna()
            df.loc[mask_nan, "node_category"] = df.loc[mask_nan, "key_A"].map(alias_to_cat)
            # Also populate node_category_A when filled via alias
            mask_filled = mask_nan & df["node_category"].notna() & df["node_category_A"].isna()
            df.loc[mask_filled, "node_category_A"] = df.loc[mask_filled, "node_category"]

    # 6) Final guarantee
    remaining_nan = int(df["node_category"].isna().sum())
    if remaining_nan > 0:
        raise RuntimeError(
            f"node_category is missing for {remaining_nan} nodes after A/B merges and fallbacks.\n"
            f"Please check join keys and source lists. "
            f"(Consider adding more aliases or verifying normalized_text/label alignment.)"
        )

    # 7) Category conflict flag (A vs B)
    mask_both = df["node_category_A"].notna() & df["node_category_B"].notna()
    df["node_category_conflict"] = (mask_both & (df["node_category_A"] != df["node_category_B"])).astype(int)
    df["node_category_resolved_by"] = np.where(df["node_category_conflict"] == 1, "B", "")

    # 8) Drop helper keys
    if not keep_helper_cols:
        df = df.drop(columns=["key_A", "key_B", "canonical_text", "normalized_text"], errors="ignore")

    return df


def process_one_edges_C(
    edges_c_path: str,
    nodes_b_path: str,
    a_nodelists_dir: str,
    source_col: str,
    target_col: str,
    out_dir: str,
    cfg
) -> Tuple[str, str]:
    """
    Process one edges_C CSV:
    - Build nodes_C base from source/target
    - Load corresponding nodes_A via filename mapping rule
    - Load nodes_B
    - Merge to produce nodes_C
    - Save to output/C_nodelists/nodes_{CORE}_C.csv
    Returns: (input_edges_path, output_nodesC_path)
    """
    edges_C = pd.read_csv(edges_c_path)
    if source_col not in edges_C.columns or target_col not in edges_C.columns:
        raise ValueError(f"Columns '{source_col}' and/or '{target_col}' not found in {edges_c_path}")

    nodes_C_base = build_nodes_C_from_edges(edges_C, source_col, target_col)

    nodes_a_path = map_edgesC_to_nodesA_path(edges_c_path, a_nodelists_dir, cfg)
    if not os.path.exists(nodes_a_path):
        raise FileNotFoundError(f"Node List A file not found: {nodes_a_path}")

    nodes_A = load_nodes_A(nodes_a_path)
    nodes_B = load_nodes_B(nodes_b_path)

    nodes_C = merge_nodes_C_with_A_B(nodes_C_base, nodes_A, nodes_B, keep_helper_cols=True)

    base = os.path.basename(edges_c_path)
    stem, _ = os.path.splitext(base)
    out_name = f"nodes_{stem}.csv"

    m = re.match(r"^edges_(.+)$", stem)
    if m:
        out_name = f"nodes_{m.group(1)}.csv"

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)
    nodes_C.to_csv(out_path, index=False)

    matched_A = nodes_C["canonical_text"].notna().sum() if "canonical_text" in nodes_C.columns else 0
    matched_B = nodes_C["normalized_text"].notna().sum() if "normalized_text" in nodes_C.columns else 0
    total = len(nodes_C)
    conflicts = int(nodes_C["node_category_conflict"].sum()) if "node_category_conflict" in nodes_C.columns else 0

    print(f"[OK] {base}: nodes={total}, A-matched={matched_A}, B-matched={matched_B}, "
          f"category_conflicts={conflicts}, saved -> {out_path}")

    return edges_c_path, out_path


def run_all_node_merges(cfg):
    # Run node merges for all edges_C files in OUTPUT_C_DIR.
    edges_c_dir = getattr(cfg, "OUTPUT_C_DIR", "output/C_edgelists")
    a_nodelists_dir = getattr(cfg, "INPUT_A_NODELISTS_DIR", "data/A_nodelists")
    nodes_b_path = getattr(cfg, "INPUT_NODES_B_PATH", "data/nodes_B.csv")
    out_dir = getattr(cfg, "OUTPUT_C_NODELISTS_DIR", "output/C_nodelists")
    source_col = getattr(cfg, "OUTPUT_SOURCE_COL", "source")
    target_col = getattr(cfg, "OUTPUT_TARGET_COL", "target")

    paths = sorted(glob.glob(os.path.join(edges_c_dir, "*.csv")))
    if not paths:
        print(f"[WARN] No edges_C files found in: {edges_c_dir}")
        return

    results = []
    for p in paths:
        try:
            res = process_one_edges_C(
                edges_c_path=p,
                nodes_b_path=nodes_b_path,
                a_nodelists_dir=a_nodelists_dir,
                source_col=source_col,
                target_col=target_col,
                out_dir=out_dir,
                cfg=cfg
            )
            results.append(res)
        except Exception as e:
            print(f"[ERROR] {p}: {e}")

    print(f"Done. Processed {len(results)} files.")