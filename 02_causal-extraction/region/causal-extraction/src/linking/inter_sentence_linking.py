# Inter-sentence and paragraph-level causal linking.
# Generates candidate pairs within +/- k sentences and applies a simple classifier score.
# If a trained relation classifier is not provided, uses a lightweight heuristic.

import re
from pathlib import Path

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

def _softmax(logits):
    x = logits - np.max(logits)
    exps = np.exp(x)
    return exps / np.sum(exps)

def _score_pair(text_cause, text_effect, context_text, tokenizer, model):
    # Concatenate inputs and score as a binary classification
    combined = f"CAUSE: {text_cause} [SEP] EFFECT: {text_effect} [SEP] CONTEXT: {context_text}"
    enc = tokenizer(combined, return_tensors="pt", padding=True, truncation=True, max_length=config.MAX_SEQ_LEN)
    logits = model(**enc).logits.detach().cpu().numpy()[0]
    prob = float(_softmax(logits)[1])  # probability of "causal"
    return prob

def _heuristic_pair_score(text_cause, text_effect, context_text):
    # Simple heuristic: increase score if causal markers appear in context
    t = f"{text_cause} {context_text} {text_effect}".lower()
    hits = sum(1 for p in config.CAUSAL_PATTERNS if re.search(p, t))
    base = 0.5 if hits > 0 else 0.3
    return base

def link_inter_sentence(sentences_causal_jsonl: Path, intra_edges_jsonl: Path, out_links_jsonl: Path, relation_model_dir: Path = None):
    # Build inter-sentence links from candidate spans within +/- k sentences
    sents = read_jsonl(sentences_causal_jsonl)
    intra_edges = read_jsonl(intra_edges_jsonl)
    # Index spans by sentence id
    sent_to_spans = {}
    for e in intra_edges:
        sid = e["source_sent_id"]
        sent_to_spans.setdefault(sid, []).append((e["source_text"], e["target_text"]))

    # Load relation classifier if provided
    tokenizer, model = None, None
    if relation_model_dir and relation_model_dir.exists():
        tokenizer = AutoTokenizer.from_pretrained(str(relation_model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(relation_model_dir))
        model.eval()

    # Build links
    links = []
    sid_index = {r["sent_id"]: idx for idx, r in enumerate(sents)}
    for r in sents:
        if int(r.get("causal_pred", 0)) != 1:
            continue
        sid = r["sent_id"]
        idx = sid_index[sid]
        doc_id = r["doc_id"]
        page = r["page"]
        # Collect window sentences as context
        start = max(0, idx - config.INTER_SENT_WINDOW)
        end = min(len(sents), idx + config.INTER_SENT_WINDOW + 1)
        window = sents[start:end]
        context_text = " ".join([w["text"] for w in window])
        # Candidate pairs: spans from current sentence cause/effect to neighbor sentences
        current_spans = sent_to_spans.get(sid, [])
        for w in window:
            if w["sent_id"] == sid:
                continue
            neighbor_spans = sent_to_spans.get(w["sent_id"], [])
            # Link cause from current to effect from neighbor and vice versa
            for (c_cur, e_cur) in current_spans:
                for (c_nei, e_nei) in neighbor_spans:
                    # Pair 1: current cause -> neighbor effect
                    score = _score_pair(c_cur, e_nei, context_text, tokenizer, model) if model else _heuristic_pair_score(c_cur, e_nei, context_text)
                    if score >= config.LINK_THRESHOLD:
                        links.append({
                            "edge_id": f"{sid}_to_{w['sent_id']}_l1",
                            "doc_id": doc_id,
                            "page": page,
                            "source_sent_id": sid,
                            "target_sent_id": w["sent_id"],
                            "source_text": c_cur,
                            "target_text": e_nei,
                            "explicit": False,
                            "intra_sentence": False,
                            "link_type": config.LINK_SCOPE,
                            "confidence": score
                        })
                    # Pair 2: neighbor cause -> current effect
                    score2 = _score_pair(c_nei, e_cur, context_text, tokenizer, model) if model else _heuristic_pair_score(c_nei, e_cur, context_text)
                    if score2 >= config.LINK_THRESHOLD:
                        links.append({
                            "edge_id": f"{w['sent_id']}_to_{sid}_l2",
                            "doc_id": doc_id,
                            "page": page,
                            "source_sent_id": w["sent_id"],
                            "target_sent_id": sid,
                            "source_text": c_nei,
                            "target_text": e_cur,
                            "explicit": False,
                            "intra_sentence": False,
                            "link_type": config.LINK_SCOPE,
                            "confidence": score2
                        })

    write_jsonl(links, out_links_jsonl)
    log_info(f"Wrote inter-sentence links: {out_links_jsonl} (links={len(links)})")

if __name__ == "__main__":
    # Example CLI usage:
    # python -m src.linking.inter_sentence_linking /path/sentences_causal.jsonl /path/intra_edges.jsonl /path/out_links.jsonl
    import sys
    if len(sys.argv) < 4:
        print("Usage: python -m src.linking.inter_sentence_linking <sentences_causal_jsonl> <intra_edges_jsonl> <out_links_jsonl> [relation_model_dir]")
        sys.exit(1)
    relation_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    link_inter_sentence(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), relation_dir)
