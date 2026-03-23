import os
import numpy as np
import pandas as pd

import json
import glob
import random
import warnings
import itertools
import networkx as nx

import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 16
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['axes.titlesize'] = 20 
plt.rcParams['xtick.labelsize'] = 16 
plt.rcParams['ytick.labelsize'] = 16 
plt.rcParams['legend.fontsize'] = 16 

from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from sklearn.preprocessing import StandardScaler

from dotenv import load_dotenv
from openai import OpenAI

from src import config

def setup_environment():
    load_dotenv()
    os.makedirs(config.OUTPUT_FOLDER, exist_ok=True)

    # Set seeds for reproducibility
    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)


def list_csv_files(folder):
    pattern = os.path.join(folder, "*.csv")
    files = sorted(glob.glob(pattern))
    return files


def filename_label(path):
    # Create label from filename and LABEL_MAP in config.
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    return config.LABEL_MAP.get(base, config.LABEL_MAP.get(name, name))


def prune_isolated_edges(G):
    """
    - Remove isolated edges (u, v) where both endpoints have degree 1 in the undirected graph.
    - After removing those edges, drop nodes that become isolated (degree 0 in directed graph).
    - Always return a DiGraph.
    """
    # For safety: if G is None or trivial, just return it
    if G is None:
        return nx.DiGraph()
    if G.number_of_edges() == 0 or G.number_of_nodes() == 0:
        return G

    try:
        Gu = G.to_undirected()

        # Find undirected edges whose endpoints both have degree 1
        to_remove_pairs = []
        for u, v in Gu.edges():
            if Gu.degree(u) == 1 and Gu.degree(v) == 1:
                to_remove_pairs.append((u, v))

        # Remove those edges from the directed graph (both directions if present)
        for u, v in to_remove_pairs:
            if G.has_edge(u, v):
                G.remove_edge(u, v)
            if G.has_edge(v, u):
                G.remove_edge(v, u)

        # Remove nodes that became isolated (no incoming or outgoing edges)
        isolated_nodes = [n for n in G.nodes() if (G.in_degree(n) + G.out_degree(n)) == 0]
        if isolated_nodes:
            G.remove_nodes_from(isolated_nodes)

    except Exception as e:
        # If anything unexpected happens, log a warning and return the original graph
        print(f"[WARN] prune_isolated_edges failed: {e}. Returning original graph.")

    return G


def load_directed_graph(csv_path):
    """
    - Load a directed graph from a CSV with "source" and "target" columns.
    - Returns:
        G: nx.DiGraph
        node_texts: unique list of node texts (IDs are the texts themselves)
    """
    df = pd.read_csv(csv_path)
    if not {"source", "target"}.issubset(df.columns):
        raise ValueError(f"CSV missing required columns in {csv_path}: 'source', 'target'")

    # Clean text: strip and drop empty
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    df = df[(df["source"] != "") & (df["target"] != "")]

    G = nx.DiGraph()
    # Add edges (no weight by default)
    for s, t in zip(df["source"], df["target"]):
        G.add_edge(s, t)

    # Pruning of isolated edges
    if getattr(config, "EXCLUDE_ISOLATED_EDGES", False):
        G = prune_isolated_edges(G)
        # Guard: if pruning returned None or removed everything, keep a valid graph object
        if G is None:
            print(f"[WARN] prune_isolated_edges returned None for {os.path.basename(csv_path)}; using empty DiGraph.")
            G = nx.DiGraph()

    # Collect unique node texts (after pruning)
    node_texts = sorted(G.nodes())

    return G, node_texts

# z-score scaling for condensed distance vectors
def zscore_scale_condensed(D, eps=1e-12):
    """
    Z-score scale a condensed distance vector: mean=0, std=1.
    If std is <0 (constant vector), return zeros to avoid NaN/inf.
    """
    D = np.asarray(D, dtype=np.float64)
    mu = D.mean()
    sigma = D.std()
    if sigma > eps:
        return (D - mu) / sigma
    else:
        # constant distances: scale to zeros (no effect in fusion)
        return np.zeros_like(D, dtype=np.float64)

# make condensed distances nonnegative after any scaling
def ensure_nonnegative_condensed(D):
    """
    Shift a condensed distance vector so that min >= 0.
    This is safe after z-score scaling which may create negatives.
    """
    D = np.asarray(D, dtype=np.float64)
    dmin = D.min()
    if dmin < 0:
        D = D - dmin + 1e-2 # shift so min becomes 1e-2
    return D

# min-max scaling for condensed distance vectors
def minmax_scale_condensed(D):
    """
    Min-max scale a condensed distance vector to [0, 1].
    If constant (max == min), return zeros to avoid NaN.
    """
    D = np.asarray(D, dtype=np.float64)
    dmin, dmax = D.min(), D.max()
    if dmax > dmin:
        return (D - dmin) / (dmax - dmin)
    else:
        # constant distances: scale to zeros (no effect in fusion)
        return np.zeros_like(D, dtype=np.float64)

# NetLSD signature (heat kernel trace)
def compute_netlsd_signature(G, T=250, t_min=1e-3, t_max=1e3, use_wave=False):
    """
    NetLSD signature: heat (or wave) kernel trace over multiple time scales.
    - Heat: h(t) = sum_j exp(-t * lambda_j)
    - Wave: w(t) = sum_j cos(t * sqrt(lambda_j))
    We use normalized Laplacian eigenvalues.
    """
    # use undirected normalized Laplacian as in NetLSD
    L = nx.normalized_laplacian_matrix(G).toarray()
    # small symmetrization for numerical stability
    L = (L + L.T) / 2.0
    eigvals = np.linalg.eigvalsh(L) # ascending

    # log-spaced time samples for multi-scale shape
    ts = np.logspace(np.log10(t_min), np.log10(t_max), num=T, base=10.0)

    if not use_wave:
        # heat kernel trace
        sig = np.array([np.exp(-t * eigvals).sum() for t in ts], dtype=np.float64)
    else:
        # wave kernel trace
        sig = np.array([np.cos(t * np.sqrt(eigvals)).sum() for t in ts], dtype=np.float64)

    return sig


def compute_structure_features(G, k_eigs):
    # Return NetLSD heat-trace signature instead of ad-hoc mixed features.
    # read defaults from config if present
    T = getattr(config, "NETLSD_T", 250)
    t_min = getattr(config, "NETLSD_TMIN", 1e-3)
    t_max = getattr(config, "NETLSD_TMAX", 1e3)
    use_wave = getattr(config, "NETLSD_USE_WAVE", False)

    # NetLSD uses undirected normalized Laplacian
    Gu = G.to_undirected()
    sig = compute_netlsd_signature(Gu, T=T, t_min=t_min, t_max=t_max, use_wave=use_wave)
    return sig.astype(np.float64)


def init_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)
    return client


def embed_texts_openai(client, texts, model, batch_size=128):
    """
    - Get embeddings from OpenAI for a list of texts.
    - Returns: np.ndarray shape (len(texts), dim)
    """
    # Simple batching to avoid large payloads
    all_embeds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # Call OpenAI Embeddings API
        resp = client.embeddings.create(model=model, input=batch)
        embeds = [item.embedding for item in resp.data]
        all_embeds.extend(embeds)
    return np.array(all_embeds, dtype=np.float32)


def compute_graph_text_signature(client, node_texts, model, batch_size):
    # Compute a single signature vector for a graph by averaging the embeddings of its unique node texts.
    if len(node_texts) == 0:
        return None
    embeddings = embed_texts_openai(client, node_texts, model=model, batch_size=batch_size)
    mean_vec = embeddings.mean(axis=0)
    return mean_vec


def condensed_to_square_df(condensed, labels):
    # Convert condensed distance (from pdist) to square-form DataFrame with labels.
    mat = squareform(condensed)
    return pd.DataFrame(mat, index=labels, columns=labels)


def run_folder(data_folder=None,output_folder=None,alpha=None,k_eigs=None,model=None,linkage_method=None):
    """
    - Main pipeline runner. If args are None, values are taken from config.py.
    - Returns:
        Z: linkage matrix
        labels: list of labels in the same order used by dendrogram
    """
    setup_environment()

    data_folder = data_folder or config.DATA_FOLDER
    output_folder = output_folder or config.OUTPUT_FOLDER
    alpha = alpha if alpha is not None else config.ALPHA
    k_eigs = k_eigs if k_eigs is not None else config.K_EIGS
    model = model or config.OPENAI_EMBEDDING_MODEL
    linkage_method = linkage_method or config.LINKAGE_METHOD

    files = list_csv_files(data_folder)
    if len(files) < 1:
        raise RuntimeError(f"No CSV files found in {data_folder}.")

    print(f"[INFO] Found {len(files)} CSV files.")

    # Prepare containers
    kept_labels = []
    kept_paths = []
    struct_features = []
    text_signatures = []

    client = init_openai_client()

    # Process each file
    for path in files:
        G, node_texts = load_directed_graph(path)

        # skip graphs that became empty after pruning
        if G.number_of_edges() == 0:
            print(f"[WARN] {os.path.basename(path)}: empty after pruning isolated edges -> SKIP")
            continue

        # Keep label & path
        if filename_label(path) == "Central_and_South_America":
            kept_labels.append("Central\nand\nSouth America")
        elif filename_label(path) == "North_America":
            kept_labels.append("North\nAmerica")
        elif filename_label(path) == "Small_Islands":
            kept_labels.append("Small\nIslands")
        elif filename_label(path) == "Cities_settlements_and_key_infrastructure":
            kept_labels.append("Cities...")
        elif filename_label(path) == "Food_fibre_and_other_ecosystem_products":
            kept_labels.append("Food...")
        elif filename_label(path) == "Health_wellbeing_and_the_changing_structure_of_communities":
            kept_labels.append("Health...")
        elif filename_label(path) == "Ocean_and_coastal_ecosystems_and_their_services":
            kept_labels.append("Ocean...")
        elif filename_label(path) == "Poverty_livelihoods_and_sustainable_development":
            kept_labels.append("Poverty...")
        elif filename_label(path) == "Terrestrial_and_freshwater_ecosystems_and_their_services":
            kept_labels.append("Terrestrial...")          
        else:
            kept_labels.append(filename_label(path))
        kept_paths.append(path)

        # Structure features
        sf = compute_structure_features(G, k_eigs=k_eigs)
        struct_features.append(sf)

        # Text signature (mean embedding)
        sig = compute_graph_text_signature(
            client, node_texts=node_texts,
            model=model, batch_size=config.OPENAI_BATCH_SIZE
        )
        if sig is None:
            warnings.warn(f"No node texts in {path}; using zero signature.")
            text_signatures.append(None)
        else:
            text_signatures.append(sig)

        print(f"[INFO] {os.path.basename(path)}: nodes={G.number_of_nodes()} edges={G.number_of_edges()} texts={len(node_texts)}")

    # require at least 2 valid graphs after skipping
    if len(kept_labels) < 2:
        raise RuntimeError("Need at least 2 non-empty graphs after pruning to compute pairwise distances.")

    # # Build matrices
    # struct_features = np.vstack(struct_features)  # shape (n_graphs_kept, d_struct)

    # # Standardize structure features (z-score)
    # scaler = StandardScaler()
    # struct_features_std = scaler.fit_transform(struct_features)

    # # Structure distances (Euclidean)
    # D_struct = pdist(struct_features_std, metric="euclidean")

    # Build matrices of NetLSD signatures
    struct_features = np.vstack(struct_features)  # shape (n_graphs_kept, T)

    # NetLSD uses plain L2 between signatures; no z-score here
    D_struct = pdist(struct_features, metric="euclidean")

    # Text distances (cosine), handling None signatures
    dims = [len(sig) for sig in text_signatures if sig is not None]
    if len(dims) == 0:
        raise RuntimeError("All text signatures are empty for the kept graphs.")
    emb_dim = dims[0]

    text_matrix = []
    for sig in text_signatures:
        if sig is None:
            text_matrix.append(np.zeros(emb_dim, dtype=np.float32))
        else:
            text_matrix.append(sig.astype(np.float32))
    text_matrix = np.vstack(text_matrix)

    D_text = pdist(text_matrix, metric="cosine")

    # scaling per modality before fusion
    mode = getattr(config, "DISTANCE_SCALING_MODE", None)
    if mode == "zscore":
        # z-score can create negative entries; fix scales and nonnegativity
        D_struct = zscore_scale_condensed(D_struct)
        D_text   = zscore_scale_condensed(D_text)

        # ensure nonnegative (required by linkage)
        D_struct = ensure_nonnegative_condensed(D_struct)
        D_text   = ensure_nonnegative_condensed(D_text)

    elif mode == "minmax":
        # already nonnegative in [0, 1]
        D_struct = minmax_scale_condensed(D_struct)
        D_text   = minmax_scale_condensed(D_text)

    # fuse after per-modality scaling
    D_fusion = alpha * D_struct + (1.0 - alpha) * D_text

    # final safety: guarantee nonnegative before linkage
    D_fusion = ensure_nonnegative_condensed(D_fusion)

    # Save CSV (square)
    df_struct = condensed_to_square_df(D_struct, kept_labels)
    df_text = condensed_to_square_df(D_text, kept_labels)
    df_fusion = condensed_to_square_df(D_fusion, kept_labels)

    df_struct.to_csv(os.path.join(output_folder, "distances_struct.csv"), encoding="utf-8")
    df_text.to_csv(os.path.join(output_folder, "distances_text.csv"), encoding="utf-8")
    df_fusion.to_csv(os.path.join(output_folder, "distances_fusion.csv"), encoding="utf-8")

    print("[INFO] Saved distance CSVs to", output_folder)

    # Clustering & plot
    Z = linkage(D_fusion, method=linkage_method, optimal_ordering=True)

    plt.figure(figsize=(10, 6))

    k = 4  # number of clusters (colors we want)
    # threshold would be suitable between Z[-(k-1),2] and Z[-k,2] 
    h1 = Z[-(k-1), 2]
    h0 = Z[-k, 2] if k <= Z.shape[0] else 0.0
    t = (h0 + h1) / 2.0 
    
    Z2 = Z.copy()
    Z2[:,2] = Z2[:,2] ** 0.6

    # Clustering with fusion distance
    dendrogram(Z2, labels=kept_labels, leaf_rotation=0, leaf_font_size=18, color_threshold=t) # color_threshold=None, t
    plt.tight_layout()
    out_path = os.path.join(output_folder, config.DENDROGRAM_FILENAME)
    plt.savefig(out_path, dpi=config.DENDROGRAM_DPI)
    plt.close()
    print("[INFO] Saved dendrogram to", out_path)

    # Cophenetic correlation
    coph_corr, _ = cophenet(Z, D_fusion)
    print(f"[INFO] Cophenetic correlation: {coph_corr:.3f}")

    return Z, kept_labels


def run_with_alpha(alpha_value,data_folder=None,output_folder=None,k_eigs=None,model=None,linkage_method=None,save_outputs=True):
    """
    Run the pipeline with a given alpha and return cophenetic correlation.
    If save_outputs=True, it will overwrite outputs (CSV and dendrogram) using config filenames.
    Returns:
        result: dict with keys:
            'Z': linkage matrix
            'labels': dendrogram labels
            'cophenetic': float
            'fusion_square': pd.DataFrame  # fusion distance matrix (square)
            'struct_square': pd.DataFrame
            'text_square': pd.DataFrame
    """
    # Execute pipeline with alpha override
    Z, labels = run_folder(
        data_folder=data_folder or config.DATA_FOLDER,
        output_folder=output_folder or config.OUTPUT_FOLDER,
        alpha=alpha_value,
        k_eigs=k_eigs if k_eigs is not None else config.K_EIGS,
        model=model or config.OPENAI_EMBEDDING_MODEL,
        linkage_method=linkage_method or config.LINKAGE_METHOD
    )

    # Load fusion distances (square) saved by run_folder
    import os
    import pandas as pd

    fusion_csv = os.path.join(output_folder or config.OUTPUT_FOLDER, "distances_fusion.csv")
    struct_csv = os.path.join(output_folder or config.OUTPUT_FOLDER, "distances_struct.csv")
    text_csv = os.path.join(output_folder or config.OUTPUT_FOLDER, "distances_text.csv")

    df_fusion = pd.read_csv(fusion_csv, index_col=0)
    df_struct = pd.read_csv(struct_csv, index_col=0)
    df_text = pd.read_csv(text_csv, index_col=0)

    # Convert square matrix to condensed distance vector for cophenet
    D_fusion_condensed = squareform(df_fusion.values)
    from scipy.cluster.hierarchy import cophenet
    coph_corr, _ = cophenet(Z, D_fusion_condensed)

    result = {
        "Z": Z,
        "labels": labels,
        "cophenetic": float(coph_corr),
        "fusion_square": df_fusion,
        "struct_square": df_struct,
        "text_square": df_text,
    }

    return result


def save_heatmap(df_square, out_path, dpi=300):
    plt.figure(figsize=(6, 5))
    plt.imshow(df_square.values, cmap="viridis", aspect="equal")
    plt.xticks(ticks=range(len(df_square.columns)), labels=df_square.columns, rotation=90)
    plt.yticks(ticks=range(len(df_square.index)), labels=df_square.index)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


if __name__ == "__main__":
    Z, labels = run_folder()
