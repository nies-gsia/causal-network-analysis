import os
import glob
import unicodedata
from collections import deque, defaultdict
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from openai import OpenAI

# Utility functions
def normalize_text(s: str) -> str:
    # Normalize text: NFKC, lowercase, strip spaces.
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    return s.strip().lower()

def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    # L2 normalize vectors for cosine similarity.
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / norms


# Embedding functions
def embed_texts(client: OpenAI, texts: list[str], model: str) -> np.ndarray:
    # Get embeddings from OpenAI API for a list of texts.
    resp = client.embeddings.create(model=model, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    return vecs


# BFS function
def bfs_edges(root: str, adjacency: dict[str, list[str]], depth: int, max_edges=None):
    # Perform BFS from root node up to given depth and return edges.
    edges = []
    visited = set([root])
    q = deque([(root, 0)])
    while q:
        u, d = q.popleft()
        for v in adjacency.get(u, []):
            edges.append((u, v))
            if max_edges and len(edges) >= max_edges:
                return edges
            if v not in visited and d < depth:
                visited.add(v)
                q.append((v, d + 1))
    return edges


# Main processing functions
def build_B_resources(df_B: pd.DataFrame, cfg):
    """
    Prepare B graph resources:
      - nodes_B: unique node strings in B
      - vecs_B: embeddings for nodes_B (L2-normalized)
      - adjacency: adjacency list for BFS
      - client: OpenAI client
      - B_edges: set of directed edges in B (for direction conflict resolution)
      - B_weight: dict of edge -> weight (used only if available)
    """
    # Collect unique node set from B edges
    nodes_B = sorted(set(df_B[cfg.B_SOURCE_COL]) | set(df_B[cfg.B_TARGET_COL]))
    if cfg.NORMALIZE_TEXT:
        nodes_B = [normalize_text(s) for s in nodes_B]

    # Load API key and initialize OpenAI client
    load_dotenv()
    client = OpenAI()

    # Compute embeddings for B nodes
    vecs_B = embed_texts(client, nodes_B, cfg.EMBEDDING_MODEL_NAME)
    vecs_B = l2_normalize(vecs_B)

    # Build adjacency list for BFS and B edge sets
    adjacency = {}
    B_edges = set()
    B_weight = {}

    has_weight = hasattr(cfg, "B_WEIGHT_COL") and (cfg.B_WEIGHT_COL in df_B.columns)

    # Prepare weight series if exists
    if has_weight:
        w_ser = pd.to_numeric(df_B[cfg.B_WEIGHT_COL], errors="coerce")
    else:
        w_ser = None

    for idx, row in df_B.iterrows():
        u_raw = row[cfg.B_SOURCE_COL]
        v_raw = row[cfg.B_TARGET_COL]
        u = normalize_text(u_raw) if cfg.NORMALIZE_TEXT else str(u_raw)
        v = normalize_text(v_raw) if cfg.NORMALIZE_TEXT else str(v_raw)

        adjacency.setdefault(u, []).append(v)
        B_edges.add((u, v))

        if has_weight:
            ww = float(w_ser.iloc[idx]) if pd.notna(w_ser.iloc[idx]) else np.nan
            B_weight[(u, v)] = ww

    return nodes_B, vecs_B, adjacency, client, B_edges, B_weight


def nearest_in_B(text, nodes_B, vecs_B, client, cfg, threshold: float):
    # Find the most similar node in B for given text using cosine similarity.
    x = normalize_text(text) if cfg.NORMALIZE_TEXT else str(text)
    vx = embed_texts(client, [x], cfg.EMBEDDING_MODEL_NAME)
    vx = l2_normalize(vx)[0]  # shape: (dim,)
    scores = vecs_B @ vx
    i = int(np.argmax(scores))
    score = float(scores[i])
    best = nodes_B[i]
    return (best, score) if score >= threshold else (None, score)


def process_A_file(path_A, nodes_B, vecs_B, adjacency_B, client, cfg, B_edges, B_weight):
    """
    Process one A file:
      1) For each A edge endpoint, optionally map to nearest B node using adaptive threshold.
      2) Add A-derived edge (after replacement).
      3) If A-derived direction conflicts with B (reverse edge exists in B), flip A edge to match B direction.
      4) BFS from matched B nodes and add B-derived edges.
      5) Output integrated edges with provenance columns.
    """
    df_A = pd.read_csv(path_A)
    a_src = df_A[cfg.A_SOURCE_COL].astype(str)
    a_tgt = df_A[cfg.A_TARGET_COL].astype(str)

    if cfg.NORMALIZE_TEXT:
        a_src = a_src.apply(normalize_text)
        a_tgt = a_tgt.apply(normalize_text)

    # # Adaptive thresholding (per A file)
    # unique_a_nodes = pd.Series(pd.concat([a_src, a_tgt])).dropna().astype(str).unique().tolist()
    # if len(unique_a_nodes) > 0:
    #     vecs_A = embed_texts(client, unique_a_nodes, cfg.EMBEDDING_MODEL_NAME)
    #     vecs_A = l2_normalize(vecs_A)  # (nA, dim)
    #     scores_AB = vecs_A @ vecs_B.T  # (nA, nB)
    #     max_scores = scores_AB.max(axis=1)
    #     p = getattr(cfg, "ADAPTIVE_THRESHOLD_PERCENTILE", 95)
    #     adaptive_threshold = float(np.percentile(max_scores, p))
    # else:
    #     adaptive_threshold = getattr(cfg, "SIMILARITY_THRESHOLD", 0.8)

    # print(f"adaptive_threshold was set to {adaptive_threshold}")

    # Adaptive thresholding (per A file)
    unique_a_nodes = pd.Series(pd.concat([a_src, a_tgt])).dropna().astype(str).unique().tolist()
    if len(unique_a_nodes) > 0:
        vecs_A = embed_texts(client, unique_a_nodes, cfg.EMBEDDING_MODEL_NAME)
        vecs_A = l2_normalize(vecs_A)
        scores_AB = vecs_A @ vecs_B.T
        scores_AB = np.clip(scores_AB, -1.0, 1.0)  # numeric safety

        max_scores = scores_AB.max(axis=1)

        p = getattr(cfg, "ADAPTIVE_THRESHOLD_PERCENTILE", 95)
        hi = getattr(cfg, "SIM_THRESHOLD_MAX", 0.95)
        lo = getattr(cfg, "SIM_THRESHOLD_MIN", 0.75)
        eps = getattr(cfg, "SIM_THRESHOLD_EPS", 1e-3)

        # Exclude exact string matches (when normalized)
        if cfg.NORMALIZE_TEXT:
            set_B = set(nodes_B)  # nodes_B are normalized earlier if NORMALIZE_TEXT=True
            mask_non_exact = np.array([a not in set_B for a in unique_a_nodes], dtype=bool)
            if mask_non_exact.any():
                base_vals = max_scores[mask_non_exact]
            else:
                base_vals = max_scores
        else:
            base_vals = max_scores

        adaptive_threshold = float(np.percentile(base_vals, p))
        adaptive_threshold = float(np.clip(adaptive_threshold - eps, lo, hi))
    else:
        adaptive_threshold = getattr(cfg, "SIMILARITY_THRESHOLD", 0.80)

    print(f"adaptive_threshold was set to {adaptive_threshold}")

    # Edge metadata store (key: (u,v) -> meta dict)
    edge_meta = {}

    def upsert_edge(u, v, from_source: str, conflict_reverse: int = 0):
        """
        Upsert an edge with provenance and conflict flags.
        from_source: "A" or "B"
        """
        key = (u, v)
        if key not in edge_meta:
            edge_meta[key] = {
                "from_A": 0,
                "from_B": 0,
                "conflict_reverse": 0,
                "resolved_by": "B",
                # weight: we store if available
                "weight": np.nan,
            }
        if from_source == "A":
            edge_meta[key]["from_A"] = 1
        elif from_source == "B":
            edge_meta[key]["from_B"] = 1
        else:
            raise ValueError("from_source must be 'A' or 'B'")

        edge_meta[key]["conflict_reverse"] = max(edge_meta[key]["conflict_reverse"], int(conflict_reverse))

        # Attach B weight if available for this directed edge
        if key in B_weight:
            edge_meta[key]["weight"] = B_weight[key]

    # Main loop over A edges
    for orig_a, orig_b in zip(a_src, a_tgt):
        # 1) Find best matches in B for both endpoints using adaptive threshold
        best_a, score_a = nearest_in_B(orig_a, nodes_B, vecs_B, client, cfg, adaptive_threshold)
        best_b, score_b = nearest_in_B(orig_b, nodes_B, vecs_B, client, cfg, adaptive_threshold)

        # 2) Replace endpoints where a B match exists (else keep original)
        repl_a = best_a if best_a is not None else orig_a
        repl_b = best_b if best_b is not None else orig_b

        # 3) Direction conflict resolution (B is the reference)
        # If reverse exists in B and forward does not, flip A edge to match B.
        u, v = repl_a, repl_b
        conf_rev = 0
        if ((v, u) in B_edges) and ((u, v) not in B_edges):
            u, v = v, u
            conf_rev = 1

        # 4) Add the normalized (and possibly flipped) A edge
        upsert_edge(u, v, from_source="A", conflict_reverse=conf_rev)

        # 5) BFS from matched B roots and add B edges
        roots = []
        if best_a is not None:
            roots.append(best_a)
        if best_b is not None:
            roots.append(best_b)

        for r in set(roots):
            for (x, y) in bfs_edges(r, adjacency_B, depth=cfg.BFS_DEPTH, max_edges=getattr(cfg, "MAX_BFS_EDGES", None)):
                upsert_edge(x, y, from_source="B", conflict_reverse=0)


    # Convert to DataFrame and save
    rows = []
    include_weight = bool(getattr(cfg, "OUTPUT_INCLUDE_WEIGHT", False))

    for (u, v), m in edge_meta.items():
        if m["from_A"] and m["from_B"]:
            origin = "A+B"
        elif m["from_A"]:
            origin = "A"
        else:
            origin = "B"

        if include_weight:
            rows.append((u, v, origin, m["conflict_reverse"], m["resolved_by"], m["weight"]))
        else:
            rows.append((u, v, origin, m["conflict_reverse"], m["resolved_by"]))

    if include_weight:
        df_C = pd.DataFrame(
            rows,
            columns=[cfg.OUTPUT_SOURCE_COL, cfg.OUTPUT_TARGET_COL, "origin", "conflict_reverse", "resolved_by", "weight"]
        )
    else:
        df_C = pd.DataFrame(
            rows,
            columns=[cfg.OUTPUT_SOURCE_COL, cfg.OUTPUT_TARGET_COL, "origin", "conflict_reverse", "resolved_by"]
        )

    # Remove duplicates (should be none, but safe)
    df_C = df_C.drop_duplicates()

    base = os.path.basename(path_A)
    name, _ = os.path.splitext(base)
    out_path = os.path.join(cfg.OUTPUT_C_DIR, f"{name}{cfg.OUTPUT_SUFFIX}")
    os.makedirs(cfg.OUTPUT_C_DIR, exist_ok=True)
    df_C.to_csv(out_path, index=False)

    return out_path


def run_all(cfg):
    # Main entry: process all A files and save results.
    df_B = pd.read_csv(cfg.INPUT_B_PATH)

    # Ensure needed columns exist
    required = {cfg.B_SOURCE_COL, cfg.B_TARGET_COL}
    missing = required - set(df_B.columns)
    if missing:
        raise ValueError(f"Missing columns in B: {missing} from {cfg.INPUT_B_PATH}")

    # If weight is to be used, ensure cfg has B_WEIGHT_COL; default to "weight" if present
    if not hasattr(cfg, "B_WEIGHT_COL"):
        if "weight" in df_B.columns:
            cfg.B_WEIGHT_COL = "weight"

    # Normalize B endpoints (keep other columns)
    df_B = df_B.copy()
    df_B[cfg.B_SOURCE_COL] = df_B[cfg.B_SOURCE_COL].astype(str)
    df_B[cfg.B_TARGET_COL] = df_B[cfg.B_TARGET_COL].astype(str)

    if cfg.NORMALIZE_TEXT:
        df_B[cfg.B_SOURCE_COL] = df_B[cfg.B_SOURCE_COL].apply(normalize_text)
        df_B[cfg.B_TARGET_COL] = df_B[cfg.B_TARGET_COL].apply(normalize_text)

    # Prepare B resources
    nodes_B, vecs_B, adjacency_B, client, B_edges, B_weight = build_B_resources(df_B, cfg)

    # Process all A files
    paths_A = sorted(glob.glob(os.path.join(cfg.INPUT_A_DIR, cfg.FILE_PATTERN_A)))
    results = []
    for p in paths_A:
        out = process_A_file(p, nodes_B, vecs_B, adjacency_B, client, cfg, B_edges, B_weight)
        results.append((p, out))

    # Print summary
    print(f"Processed {len(results)} files:")
    for src, dst in results:
        print(f"{src} -> {dst}")