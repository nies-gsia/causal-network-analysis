# Heuristic weak labels for causal sentence candidates.

import re
from pathlib import Path

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

def _is_causal_by_rule(text: str):
    # Returns 1 if causal patterns found and neg/cond hits <= threshold, else 0
    t = text.lower().strip()
    if any(re.search(p, t) for p in config.CAUSAL_PATTERNS):
        neg_hits = sum(1 for p in config.NEG_OR_COND_PATTERNS if re.search(p, t))
        return 1 if neg_hits <= config.NEG_OR_COND_MAX else 0
    return 0

def add_weak_labels(sentences_jsonl_path: Path, out_jsonl_path: Path):
    # Read sentences, append weak_label, write out
    sents = read_jsonl(sentences_jsonl_path)
    for row in sents:
        row["weak_label"] = _is_causal_by_rule(row.get("text", ""))
    write_jsonl(sents, out_jsonl_path)
    log_info(f"Wrote weak-labeled sentences: {out_jsonl_path} (records={len(sents)})")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.weak.weak_labels <sentences_jsonl> <out_weak_jsonl>")
        sys.exit(1)
    add_weak_labels(Path(sys.argv[1]), Path(sys.argv[2]))
