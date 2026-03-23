INPUT_A_DIR = "../data/A_edgelists" # Directory containing multiple A CSV files
INPUT_B_PATH = "../data/edges_B.csv" # Single B CSV file
OUTPUT_C_DIR = "../output/C_edgelists"

A_SOURCE_COL = "source_text"
A_TARGET_COL = "target_text"
B_SOURCE_COL = "source_surface_text"
B_TARGET_COL = "target_surface_text"

OUTPUT_SOURCE_COL = "source"
OUTPUT_TARGET_COL = "target"

B_WEIGHT_COL = "weight"
OUTPUT_INCLUDE_WEIGHT = False 

# Embedding settings
EMBEDDING_MODEL_NAME = "text-embedding-3-large"
SIMILARITY_THRESHOLD = 0.80 # Threshold for semantic similarity
ADAPTIVE_THRESHOLD_PERCENTILE = 95
NORMALIZE_TEXT = True # Apply text normalization (lowercase, strip, NFKC)

# BFS settings
DIRECTED = True # Treat B as directed graph
BFS_DEPTH = 2
MAX_BFS_EDGES = None  # Limit for BFS edges (None = unlimited)

# File patterns and output naming
FILE_PATTERN_A = "*.csv" # Pattern to find A files
OUTPUT_SUFFIX = "_C.csv" # Suffix for output files

# Logging, Misc
LOG_LEVEL = "INFO"
RANDOM_SEED = 42

# A NodeList naming convention
INPUT_A_NODELISTS_DIR = "../data/A_nodelists"
INPUT_NODES_B_PATH   = "../data/nodes_B.csv"
OUTPUT_C_NODELISTS_DIR = "../output/C_nodelists"
A_CORE_EXTRACT_REGEX = r"^edges_(.+)_C$" # extract CORE from 'edges_{CORE}_C.csv'
A_NODELIST_PREFIX   = "node_list_" # e.g., 'node_list_A_1.csv
A_NODELIST_SUFFIX   = ".csv"

# Node list paths
INPUT_A_NODELISTS_DIR = "../data/A_nodelists" # multiple Node List A files
INPUT_NODES_B_PATH   = "../data/nodes_B.csv" # single Node List B file

# Output directory for Node List C
OUTPUT_C_NODELISTS_DIR = "../output/C_nodelists"
