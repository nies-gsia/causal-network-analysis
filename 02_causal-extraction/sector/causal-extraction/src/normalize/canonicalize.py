# Rule-based normalization to produce canonical keys for grouping nodes.

import re
import unicodedata
from pathlib import Path
from collections import defaultdict

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

def _deaccent(text: str):
    # Normalize Unicode accents (e.g., CO₂ -> CO2)
    n = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in n if not unicodedata.combining(ch))

def _simple_lemmatize_token(tok: str):
    # Simple lemmatization heuristics for English
    if not tok:
        return tok
    t = tok
    # Plural to singular
    if config.PLURAL_TO_SINGULAR:
        if t.endswith("ies") and len(t) > 3:
            t = t[:-3] + "y"
        elif t.endswith("es") and len(t) > 2:
            t = t[:-2]
        # elif t.endswith("s") and len(t) > 1 and not t.endswith("ss"):
        #     t = t[:-1]
    return t

# deprecated
# def _normalize(text: str): 
#     # Apply normalization steps based on config
#     t = text.strip()
#     if config.DEACCENT:
#         t = _deaccent(t)
#     if config.LOWERCASE_NORMALIZE:
#         t = t.lower()
#     if config.REMOVE_PUNCTUATION:
#         t = re.sub(r"[^\w\s]", " ", t)
#     if config.LEMMATIZE_SIMPLE:
#         toks = [ _simple_lemmatize_token(tok) for tok in t.split() ]
#         t = " ".join(tok for tok in toks if tok)
#     # Collapse multiple spaces
#     t = re.sub(r"\s+", " ", t).strip()
#     return t

def build_nodes_from_edges(intra_edges_jsonl: Path, inter_links_jsonl: Path, out_nodes_jsonl: Path):
    # Read edges and links, normalize source/target texts, group by canonical_key, and produce node list
    edges = []
    if intra_edges_jsonl.exists():
        edges.extend(read_jsonl(intra_edges_jsonl))
    if inter_links_jsonl and inter_links_jsonl.exists():
        edges.extend(read_jsonl(inter_links_jsonl))

    canonical_to_aliases = defaultdict(set)
    canonical_to_freq = defaultdict(int)

    for e in edges:
        for role in ["source_text", "target_text"]:
            txt = e.get(role, "")
            # canonical = _normalize(txt)
            canonical = txt
            canonical_to_aliases[canonical].add(txt)
            canonical_to_freq[canonical] += 1

    nodes = []
    for i, (canonical, aliases_set) in enumerate(canonical_to_aliases.items()):
        aliases = sorted(list(aliases_set))
        nodes.append({
            "node_id": f"n_{i:06d}",
            "canonical_text": canonical,
            "aliases": aliases,
            "freq": canonical_to_freq.get(canonical, 0),
            "degree_in": 0,   # will be filled later if needed
            "degree_out": 0
        })

    write_jsonl(nodes, out_nodes_jsonl)
    log_info(f"Wrote nodes JSONL: {out_nodes_jsonl} (nodes={len(nodes)})")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 4:
        print("Usage: python -m src.normalize.canonicalize <intra_edges_jsonl> <inter_links_jsonl> <out_nodes_jsonl>")
        sys.exit(1)
    build_nodes_from_edges(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
