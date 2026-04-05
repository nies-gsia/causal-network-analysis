from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
INTER_DIR = DATA_DIR / "intermediate"
OUT_DIR = DATA_DIR / "outputs"

PAGES_DIR = INTER_DIR / "pages"
SENTENCES_DIR = INTER_DIR / "sentences"
STAGE1_DIR = INTER_DIR / "stage1"
STAGE2_DIR = INTER_DIR / "stage2"
LINKS_DIR = INTER_DIR / "links"
NODES_DIR = INTER_DIR / "nodes"
EDGES_DIR = INTER_DIR / "edges"

EDGES_OUT_DIR = OUT_DIR / "edges"
NODES_OUT_DIR = OUT_DIR / "nodes"
REPORTS_OUT_DIR = OUT_DIR / "reports"

# Create directories if they do not exist
for d in [
    INPUT_DIR, INTER_DIR, OUT_DIR,
    PAGES_DIR, SENTENCES_DIR, STAGE1_DIR, STAGE2_DIR, LINKS_DIR, NODES_DIR, EDGES_DIR, 
    EDGES_OUT_DIR, NODES_OUT_DIR, REPORTS_OUT_DIR
]:
    d.mkdir(parents=True, exist_ok=True)

# PDF extraction (PyMuPDF)
PDF_TEXT_MODE = "dict" # page.get_text("dict") to access spans and font sizes
HEADING_FONT_SIZE_THRESHOLD = 14.0
MIN_SENT_WORDS = 5

# Sentence segmentation
SENTENCE_SPLIT_REGEX = r'(?<=[.?!;])\s+|\n\s*\n|(?m)^[-•]\s+'
# FILTER_HEADINGS = True # reduce score or drop heading-like lines

# Weak labeling (causal seeds)
CAUSAL_PATTERNS = [
    r"\bdue\s+to\b",
    r"\bas\s+a\s+result\s+of\b",
    r"\bbecause\s+of\b",
    r"\bin\s+response\s+to\b",
    r"\bin\s+the\s+absence\s+of\b",
    r"\bbecause\b",
    r"\bthereby\b",
    r"\bcause?s?\b",
    r"\bdrive?s?\b",
    r"\binduce?s?\b",
    r"\binfluence?s?\b",
    r"\blead?s?\s+to\b",
    r"\btrigger?s?\b",
    r"\bresult?s?\s+in\b",
    r"\bincrease?s?\b",
    r"\bdecrease?s?\b",
    r"\breduce?s?\b",
    r"\baffect?s?\b",
    r"\bcontribute?s?\s+to\b",
    r"\bexacerbate?s?\b",
    r"\bundermine?s?\b",
    r"\baccelerate?s?\b",
    r"\benable?s?\b",
    r"\bpermit?s?\b",
    r"\ballow?s?\b",
    r"\bprevent?s?\b",
    r"\bconstrain?s?\b",
    r"\brestrict?s?\b",
    r"\bdiscourage?s?\b",
    r"\bhinder?s?\b",
    r"\brestrain?s?\b",
    r"\bprotect?s?\b",
    r"\bcaused\s+by\b",
    r"\bdriven\s+by\b",
    r"\binduced\s+by\b",
    r"\binfluenced\s+by\b",
    r"\bled\s+by\b",
    r"\btriggered\s+by\b",
    r"\bresulting\s+from\b",
    r"\bincreased\s+by\b",
    r"\bdecreased\s+by\b",
    r"\breduced\s+by\b",
    r"\baffected\s+by\b",
    r"\bcontributed\s+to\s+by\b",
    r"\bexacerbated\s+by\b",
    r"\bundermined\s+by\b",
    r"\baccelerated\s+by\b",
    r"\benabled\s+by\b",
    r"\bpermitted\s+by\b",
    r"\ballowed\s+by\b",
    r"\bprevented\s+by\b",
    r"\bconstrained\s+by\b",
    r"\brestricted\s+by\b",
    r"\bdiscouraged\s+by\b",
    r"\bhindered\s+by\b",
    r"\brestrained\s+by\b",
    r"\bprotected\s+from\b"
]
NEG_OR_COND_PATTERNS = [
    r"\bnot\b",
    r"\bunlikely\b"
    # r"\bif\b",
    # r"\bmay\b",
    # r"\bcould\b",
    # r"\bmight\b"
]
NEG_OR_COND_MAX = 1
# DEVSET_PER_CLASS = 200 # target manual labels per class (optional)

# Stage 1: ClimateBERT classifier
CLIMATEBERT_ID = "climatebert/distilroberta-base-climate-f"
MAX_SEQ_LEN = 256
STAGE1_LR = 2e-5
STAGE1_EPOCHS = 5
STAGE1_BATCH_TRAIN = 16
STAGE1_BATCH_EVAL = 32
STAGE1_MODEL_DIR = STAGE1_DIR / "causal_cls_model"

# Stage 2: CRF span extraction
CRF_ALGO = "lbfgs"
CRF_C1 = 0.1 # L1 regularization
CRF_C2 = 0.1 # L2 regularization
USE_POS_TAGS = False # keep False to avoid heavy dependencies
BIO_TAGS = ["B-CAUSE", "I-CAUSE", "B-EFFECT", "I-EFFECT", "O"]

# Inter-sentence linking
INTER_SENT_WINDOW = 3 # +/- k sentences within the same paragraph or page
LINK_THRESHOLD = 0.7 # keep threshold high initially
LINK_SCOPE = "paragraph" # "sentence" | "paragraph" | "section"

# Normalization and grouping
LOWERCASE_NORMALIZE = True
DEACCENT = True # Unicode normalize CO₂ -> CO2
REMOVE_PUNCTUATION = True
LEMMATIZE_SIMPLE = True # simple heuristic rules, not spaCy
PLURAL_TO_SINGULAR = True

# Export thresholds
EDGE_CONF_MIN_EXPORT = 0.0

# OpenAI labeling
OPENAI_MODEL = "gpt-5.2"
LABELING_BATCH_SIZE = 50
OPENAI_MAX_TOKENS = 1024
LABEL_CATEGORIES = ["loss", "damage", "adaptation"]

# Reproducibility
GLOBAL_SEED = 42