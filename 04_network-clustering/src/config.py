# I/O
DATA_FOLDER = "../data"
OUTPUT_FOLDER = "../outputs"

# OpenAI Embeddings
OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"
OPENAI_BATCH_SIZE = 128 # batch size for API calls

# Structure features
K_EIGS = 20  # number of top eigenvalues for normalized Laplacian (padded if smaller)
# USE_RECIPROCITY = True # include directed reciprocity
# COMPUTE_AVG_SHORTEST_PATH = True # compute average shortest path in largest SCC (small graphs)
NETLSD_T = 250
NETLSD_TMIN = 1e-3
NETLSD_TMAX = 1e3
NETLSD_USE_WAVE = False

# Distance fusion
ALPHA = 0.5 # weight for structure vs text distances
LINKAGE_METHOD = "average" # hierarchical clustering method
DISTANCE_SCALING_MODE = "zscore" # minmax, zscore, no scaling

# Plot
DENDROGRAM_FILENAME = "dendrogram.svg"
DENDROGRAM_DPI = 300

# Misc
RANDOM_SEED = 42

# Mapping long filenames to short labels (Leaving empty is okay if not necessary.)
LABEL_MAP = {
    # "very_long_filename.csv": "short_name"
}

# Remove isolated edges (pairs with degree-1 on both ends)
EXCLUDE_ISOLATED_EDGES = True 