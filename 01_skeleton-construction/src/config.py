import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

# Input and output paths
PDF_RAW_DIR = DATA_DIR / "pdfs_raw"
TEXT_PAGES_PATH = DATA_DIR / "text_pages.jsonl"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
SENTENCES_PATH = DATA_DIR / "sentences.jsonl"
LABEL_MAPPING_PATH = DATA_DIR / "node_merge_mapping.xlsx"

CANDIDATES_DIR = OUTPUT_DIR / "candidates"
CANDIDATES_RAW_PATH = CANDIDATES_DIR / "candidates_raw.csv"
CANDIDATES_UNIQUE_EXCEL_PATH = CANDIDATES_DIR / "candidates_unique.xlsx"
CANDIDATES_UNIQUE_EXCEL_FLAGGED_PATH = CANDIDATES_DIR / "candidates_unique_flagged.xlsx"
CANDIDATES_UNIQUE_REVISED_PATH = CANDIDATES_DIR / "candidates_unique_revised.xlsx"
CANDIDATES_LABELED_PATH = CANDIDATES_DIR / "candidates_labeled.xlsx"

NODES_DIR = OUTPUT_DIR / "nodes"
NODE_LIST_PATH = NODES_DIR / "node_list.csv"
NODE_OCCURRENCES_PATH = NODES_DIR / "node_occurrences.csv"
NODE_LIST_MERGED_PATH = NODES_DIR / "node_list_merged.csv"

EDGES_DIR = OUTPUT_DIR / "edges"
EDGE_COOCCURRENCE_PATH = EDGES_DIR / "edge_cooccurrence.csv"
EDGE_COOCCURRENCE_MERGED_PATH = EDGES_DIR / "edge_cooccurrence_merged.csv"

# Chunking parameters
MAX_CHUNK_CHARS = 1800 # max characters per chunk
MIN_CHUNK_CHARS = 200 # minimum characters before merging with next piece

# Candidate extraction parameters
MIN_CANDIDATE_LEN = 3 # minimum length of candidate phrase
MAX_CANDIDATE_LEN = 80 # maximum length of candidate phrase
MIN_CANDIDATE_TOKENS = 1
MAX_CANDIDATE_TOKENS = 6

# Candidate unique filter parameter
MIN_OCCURRENCE = 18
LLM_FLAG_BATCH_SIZE = 20

# LLM / OpenAI parameters
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5.2")

# LLM batch size (number of candidates per API call)
LLM_CANDIDATE_BATCH_SIZE = 5

# How many top candidates (by total_occurrences) to send to LLM.
# If None or 0, all candidates are labeled.
LLM_CANDIDATE_TOP_K = 0

# For reproducibility
OPENAI_TEMPERATURE = 0.0
OPENAI_MAX_TOKENS = 1024

# Minimum edge weight
MIN_EDGE_WEIGHT = 26

# Categories for climate-related nodes
CATEGORY_LOSS = "loss"
CATEGORY_DAMAGE = "damage"
CATEGORY_ADAPTATION = "adaptation"
CATEGORY_OTHER = "other"

ALLOWED_NODE_CATEGORIES = [
    CATEGORY_LOSS,
    CATEGORY_DAMAGE,
    CATEGORY_ADAPTATION,
    CATEGORY_OTHER,
]

# Upstream, downstream role for nodes
ROLE_UPSTREAM = "upstream"
ROLE_DOWNSTREAM = "downstream"
ROLE_BOTH_UNCLEAR = "both_or_unclear"

ALLOWED_NODE_ROLES = [
    ROLE_UPSTREAM,
    ROLE_DOWNSTREAM,
    ROLE_BOTH_UNCLEAR,
]

PARAGRAPH_SEPARATOR_PATTERNS = [
    r"\n\s*\n", # "\n\n", "\n \n", etc.
    r"\n\s*\n\s*•\s*",
    r"\n\s*•"
]

CHUNK_CLEAN_REGEXES = [
    # remove double newlines completely
    (r"\n\n", " "),
    (r"\n", " "),
    (r"\t", " "),
    (r"• ", ""),
    # collapse over three spaces into a single space
    (r"[ ]{2,}", " "),
]

SENTENCE_SEPARATOR_PATTERNS = [
    r"(?<=[.!?])\s+",
    r"\n\s*\n",
    r"\n\s*•\s+", 
]

NOISE_CANDIDATE_REGEXES = [
    r"http[s]?://\S+",
    r"\bdoi\b",
    r"10\.\d{4,9}/\S+",
    r"\bORCID\b",

    # 2020-03-15, 2020/3/15, 2020-03 
    r"(19|20)\d{2}[-/]\d{1,2}([-/]\d{1,2})?",

    # 2014, 2020 etc.
    r"\b(19|20)\d{2}\b",
]

# whether spaCy excludes PERSON, LOCATION, MONTH, spans without any NOUN/PROPN from candidate
FILTER_PERSON_ENTITIES = True
FILTER_LOCATION_ENTITIES = True
FILTER_MONTH_NAMES = True
FILTER_DETERMINER_ONLY_PHRASES = True

MONTH_NAME_LIST = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]

DETERMINER_TOKENS = [
    "the", "a", "an",
    "this", "that", "these", "those",
    "other", "another",
    "its", "his", "her", "my", "our", "their",
]