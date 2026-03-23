# Map node occurrences to sentences for later edge extraction.

import json
from pathlib import Path

import pandas as pd

from . import config


def load_nodes(node_path=None):
    """
    Load node list and build variant mapping.
    Returns list of dict with keys: node_id, variants (list of lowercase strings).
    """
    if node_path is None:
        node_path = config.NODE_LIST_PATH
    node_path = Path(node_path)

    df = pd.read_csv(node_path)

    nodes = []
    for _, row in df.iterrows():
        node_id = row["node_id"]
        raw_variants = str(row["raw_variants"])
        variants = []
        for v in raw_variants.split(";"):
            v = v.strip()
            if v:
                variants.append(v.lower())
        if not variants:
            # Also use label as a variant
            label = str(row["label"]).strip().lower()
            if label:
                variants.append(label)
        if variants:
            nodes.append({"node_id": node_id, "variants": variants})
    return nodes


def map_node_occurrences(sentences_path, node_path, output_path):
    """
    For each sentence, check which nodes appear.
    Save node occurrences as CSV:
    doc_id,chunk_id,sent_id,node_id,surface_text,start_char,end_char
    """
    sentences_path = Path(sentences_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    nodes = load_nodes(node_path)

    occurrences = []

    with sentences_path.open("r", encoding="utf-8") as f_in:
        for line in f_in:
            rec = json.loads(line)
            doc_id = rec["doc_id"]
            chunk_id = rec["chunk_id"]
            sent_id = rec["sent_id"]
            text = rec["text"]
            text_lower = text.lower()

            for node in nodes:
                node_id = node["node_id"]
                for variant in node["variants"]:
                    start = 0
                    while True:
                        idx = text_lower.find(variant, start)
                        if idx == -1:
                            break
                        end_idx = idx + len(variant)
                        surface = text[idx:end_idx]
                        occurrences.append(
                            {
                                "doc_id": doc_id,
                                "chunk_id": chunk_id,
                                "sent_id": sent_id,
                                "node_id": node_id,
                                "surface_text": surface,
                                "start_char": idx,
                                "end_char": end_idx,
                            }
                        )
                        start = end_idx

    df = pd.DataFrame(occurrences)
    df.to_csv(output_path, index=False)
    print(f"Saved node occurrences to {output_path}")


if __name__ == "__main__":
    map_node_occurrences()