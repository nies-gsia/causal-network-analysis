"""
Span extraction with ClimateBERT + CRF (WE_BERT_CRF), CPU-only, with content-length based chunking.

- ClimateBERT (DistilRoBERTa family) embeddings are used as numeric features.
- Pre-tokenized (whitespace) inputs require add_prefix_space=True at tokenizer init (RoBERTa/GPT-2 family).
- STRICT RULE:
    * Measure chunk length WITHOUT special tokens (content-only).
    * Ensure content subwords <= (max_position_embeddings - 2).
    * Encode WITH specials and guarantee total subwords <= max_position_embeddings.
- BIO tagging is expected; training and inference share the same feature pipeline.

We assume spaCy is available and en_core_web_sm is installed.
"""

import os
import re
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import requests
import sklearn_crfsuite
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info
from src.utils.repro import set_global_seed


# Load .env for OPENAI_API_KEY, etc.
load_dotenv()


# Global init for ClimateBERT (CPU-only)
CLIMATE_BERT_NAME = "climatebert/distilroberta-base-climate-f"
DEVICE = torch.device("cpu")

_tokenizer = None
_bert_model = None
_MAX_POS = None # model.config.max_position_embeddings (e.g., 512 or 514)
_SAFE_CONTENT_SUBWORDS = None # content-only subword limit (WITHOUT specials) = _MAX_POS - 3
_SAFE_TOTAL_SUBWORDS = None # total subword limit (WITH specials) = _MAX_POS - 1

def _ensure_bert_loaded():
    """Lazy-load tokenizer/model and set safe positional budgets."""
    global _tokenizer, _bert_model, _MAX_POS, _SAFE_CONTENT_SUBWORDS, _SAFE_TOTAL_SUBWORDS
    if _tokenizer is None or _bert_model is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            CLIMATE_BERT_NAME, use_fast=True, add_prefix_space=True
        )
        _tokenizer.truncation_side = "right"

        _bert_model = AutoModel.from_pretrained(CLIMATE_BERT_NAME)
        _bert_model.eval()
        _bert_model.to(DEVICE)

        _MAX_POS = int(getattr(_bert_model.config, "max_position_embeddings", 512))
        # Guard below hardware/config max (keep one token margin)
        _SAFE_TOTAL_SUBWORDS = max(16, _MAX_POS - 1) # WITH specials
        _SAFE_CONTENT_SUBWORDS = max(8, _MAX_POS - 3) # WITHOUT specials

        try:
            _tokenizer.model_max_length = _SAFE_TOTAL_SUBWORDS
        except Exception:
            pass


# Discrete word-level features (baseline)
def _word_features(word: str) -> dict:
    """Basic discrete word-level features for CRF."""
    return {
        "lower": word.lower(),
        "is_digit": word.isdigit(),
        "prefix_1": word[:1],
        "prefix_2": word[:2],
        "suffix_1": word[-1:],
        "suffix_2": word[-2:],
        "len": str(len(word)),
    }


# Stabilize subwords & aggregate subwords -> tokens
def _normalize_long_tokens(tokens: List[str], max_chars: int = 120) -> List[str]:
    """
    Normalize overly long tokens that may explode into many subwords (e.g., URLs, hashes).
    Replace such tokens with <URL> to stabilize subword length.
    """
    norm = []
    for w in tokens:
        if len(w) > max_chars or re.match(r"https?://|www\.", w):
            norm.append("<URL>")
        else:
            norm.append(w)
    return norm

def _aggregate_subwords_to_tokens(hidden: torch.Tensor, word_ids: List[Optional[int]]) -> List[np.ndarray]:
    """
    Mean-pool subword vectors to original token level using word_ids mapping.
    """
    token_vecs: List[torch.Tensor] = []
    cur_id = -1
    cur_vecs: List[torch.Tensor] = []
    for wid, vec in zip(word_ids, hidden):
        if wid is None:
            continue  # skip specials (<s>, </s>)
        if wid != cur_id:
            if cur_vecs:
                token_vecs.append(torch.stack(cur_vecs, dim=0).mean(0))
            cur_id = wid
            cur_vecs = [vec]
        else:
            cur_vecs.append(vec)
    if cur_vecs:
        token_vecs.append(torch.stack(cur_vecs, dim=0).mean(0))
    return [v.detach().cpu().numpy() for v in token_vecs]


# Content-length based chunking (measure WITHOUT specials)
def _measure_content_subword_len(ws_tokens: List[str]) -> int:
    """
    Measure subword length WITHOUT special tokens, WITHOUT padding, WITHOUT truncation.
    """
    _ensure_bert_loaded()
    enc = _tokenizer(
        ws_tokens,
        is_split_into_words=True,
        add_special_tokens=False,  # CONTENT ONLY
        padding=False,
        truncation=False,
        return_tensors=None
    )
    ids = enc["input_ids"]
    # For a single sequence, HuggingFace returns a list[int]
    return len(ids)

def _split_into_chunks_by_content(ws_tokens: List[str]) -> List[List[str]]:
    """
    Split whitespace tokens into multiple chunks so that EACH CHUNK's
    CONTENT subword length (no specials) <= _SAFE_CONTENT_SUBWORDS.
    Cut on token boundaries only.
    """
    _ensure_bert_loaded()
    if not ws_tokens:
        return []

    chunks: List[List[str]] = []
    start = 0
    n = len(ws_tokens)

    while start < n:
        end = start + 1
        while end <= n:
            sub = ws_tokens[start:end]
            sw_len_content = _measure_content_subword_len(sub)
            if sw_len_content <= _SAFE_CONTENT_SUBWORDS:
                end += 1
                continue
            else:
                end -= 1
                break
        if end <= start:
            # Pathological case: even a single token exceeds budget (rare after normalization)
            end = start + 1
        chunks.append(ws_tokens[start:end])
        start = end
    return chunks

def _encode_chunk_with_specials(ws_tokens: List[str], return_tensors: Optional[str]):
    """
    Encode one chunk WITH special tokens, NO padding.
    Set truncation/max_length as a final guard to total subwords <= _SAFE_TOTAL_SUBWORDS.
    """
    _ensure_bert_loaded()
    return _tokenizer(
        ws_tokens,
        is_split_into_words=True,
        add_special_tokens=True, # add <s>, </s>
        padding=False,
        truncation=True, # guard
        max_length=_SAFE_TOTAL_SUBWORDS,
        return_tensors=return_tensors,
        return_attention_mask=True if return_tensors == "pt" else False,
    )

def _bert_token_embeddings_for_tokens_chunked(tokens: List[str]) -> Tuple[List[np.ndarray], List[str]]:
    """
    Build token-level embeddings with content-length based chunking:
      - Normalize long tokens.
      - Split into chunks (CONTENT subwords budget).
      - For each chunk: encode WITH specials (fast + pt), forward, aggregate subwords -> tokens.
      - Concatenate chunk results to align with original token list (no drops).
    Return:
      vecs: list[np.ndarray], kept_tokens: list[str] (same length as input tokens after normalization)
    """
    _ensure_bert_loaded()
    if not tokens:
        return [], []

    ws_tokens = _normalize_long_tokens(tokens)
    chunks = _split_into_chunks_by_content(ws_tokens)  # content-only budget

    all_token_vecs: List[np.ndarray] = []
    all_kept_tokens: List[str] = []

    for chunk in chunks:
        # Fast encode WITH specials to get word_ids
        enc_fast = _encode_chunk_with_specials(chunk, return_tensors=None)
        word_ids = enc_fast.word_ids()

        # PT encode WITH specials for model forward
        enc_pt = _encode_chunk_with_specials(chunk, return_tensors="pt")
        enc_pt = {k: v.to(DEVICE) for k, v in enc_pt.items()}

        # Final hard guard: slice tensors if residual overflow survived
        seq_len_pt = int(enc_pt["input_ids"].shape[1])
        if seq_len_pt > _SAFE_TOTAL_SUBWORDS:
            for k in ("input_ids", "attention_mask"):
                enc_pt[k] = enc_pt[k][:, :_SAFE_TOTAL_SUBWORDS]
            word_ids = word_ids[:_SAFE_TOTAL_SUBWORDS]
            seq_len_pt = _SAFE_TOTAL_SUBWORDS

        # Explicit position_ids to avoid past-length offsets
        pos_ids = torch.arange(0, seq_len_pt, device=DEVICE).unsqueeze(0)  # [1, seq_len]

        with torch.no_grad():
            out = _bert_model(**enc_pt, position_ids=pos_ids)
        hidden = out.last_hidden_state[0]  # [seq_len, hidden_size]

        # Aggregate subwords -> tokens
        token_vecs = _aggregate_subwords_to_tokens(hidden, word_ids)

        # Determine surviving original tokens (max wid in mapping)
        last_wid = max([wid for wid in word_ids if wid is not None], default=-1)
        kept = chunk[: last_wid + 1] if last_wid >= 0 else []

        # Sanity: ensure lengths match
        if len(token_vecs) != len(kept):
            hidden_size = hidden.size(-1)
            token_vecs = [np.zeros(hidden_size, dtype=np.float32) for _ in kept]

        all_token_vecs.extend(token_vecs)
        all_kept_tokens.extend(kept)

    # Align to original ws_tokens length (no drop)
    if len(all_kept_tokens) != len(ws_tokens):
        hidden_size = _bert_model.config.hidden_size
        diff = len(ws_tokens) - len(all_kept_tokens)
        if diff > 0:
            all_token_vecs.extend([np.zeros(hidden_size, dtype=np.float32) for _ in range(diff)])
            all_kept_tokens.extend(ws_tokens[len(all_kept_tokens):])

    return all_token_vecs, all_kept_tokens

def _word_features_with_bert(word: str, vec: np.ndarray) -> dict:
    """Combine discrete features with numeric BERT features for a single token."""
    feats = _word_features(word)
    for i, val in enumerate(vec):
        feats[f"bert_{i}"] = float(val)
    return feats

def _sent2features_with_bert(tokens: List[str]) -> Tuple[List[dict], List[str]]:
    """Return CRF features + kept tokens (chunked, no token drop)."""
    vecs, kept_tokens = _bert_token_embeddings_for_tokens_chunked(tokens)
    features = [_word_features_with_bert(w, v) for w, v in zip(kept_tokens, vecs)]
    return features, kept_tokens

def _sent2labels(tags: List[str]) -> List[str]:
    """Return BIO tags as-is."""
    return tags


# Training (WE_BERT_CRF)
def train_crf_bio_bert(token_tag_jsonl_path: Path, out_model_path: Path):
    """
    Train CRF from BIO-tagged, whitespace-tokenized sentences using ClimateBERT embeddings (WE_BERT_CRF).
    Chunking preserves token count; rows with initial len mismatch are skipped.
    """
    set_global_seed(seed=getattr(config, "GLOBAL_SEED", 42))
    rows = read_jsonl(token_tag_jsonl_path)
    X: List[List[dict]] = []
    y: List[List[str]] = []
    skipped = 0

    for r in rows:
        tokens = r.get("tokens", [])
        tags = r.get("tags", [])
        if not tokens or not tags or len(tokens) != len(tags):
            skipped += 1
            continue

        feats, kept_tokens = _sent2features_with_bert(tokens)
        if len(kept_tokens) != len(tags):
            skipped += 1
            continue

        X.append(feats)
        y.append(_sent2labels(tags))

    if skipped:
        log_info(f"[train_crf_bio_bert] skipped {skipped} rows due to length/tag mismatch.")

    crf = sklearn_crfsuite.CRF(
        algorithm=getattr(config, "CRF_ALGO", "lbfgs"),
        c1=getattr(config, "CRF_C1", 0.1),
        c2=getattr(config, "CRF_C2", 0.1),
        max_iterations=100,
        # random_state=getattr(config, "GLOBAL_SEED", 42)
    )
    crf.fit(X, y)

    with out_model_path.open("wb") as f:
        pickle.dump(crf, f)
    log_info(f"CRF (WE_BERT_CRF) model saved: {out_model_path}")


# Rule-based fallback
def _rule_based_spans(text: str) -> List[Tuple[str, str]]:
    """Very simple rule-based detection using causal markers; returns list of (cause_text, effect_text)."""
    t = text.strip()
    m = re.search(r"(.+?)\s+(leads to|results in|causes)\s+(.+)", t, flags=re.IGNORECASE)
    if m:
        cause = m.group(1).strip()
        effect = m.group(3).strip().rstrip(".")
        return [(cause, effect)]
    m2 = re.search(r"because of\s+(.+?),\s+(.+)", t, flags=re.IGNORECASE)
    if m2:
        cause = m2.group(1).strip()
        effect = m2.group(2).strip().rstrip(".")
        return [(cause, effect)]
    return []


# Vocabulary-based blacklist
BLACKLIST_TERMS = {
    # generic non-domain words
    "faq", "question", "chapter", "section", "figure", "table",
    "introduction", "summary", "conclusion", "note", "appendix",
    # boilerplate / navigation words
    "next", "previous", "index", "contents",
    # unwanted tokens
    "at the same time", "because", "when", "for example", "for instance", "as",
    # measurement units as standalone spans (adjust as needed)
    "kg", "km", "m", "cm",
}
BLACKLIST_PATTERNS = [
    r"\bfaq\b",
    r"\bfigure\s+\d+\b",
    r"\btable\s+\d+\b",
    r"\bchapter\s+\d+\b",
    r"\bsection\s+\d+(\.\d+)*\b",
    r"\bfor\b",
    r"\bas\b",
]

def _span_contains_blacklist(text: str) -> bool:
    """Return True if the span should be blacklisted by vocabulary rules."""
    if not text:
        return True
    t = text.strip().lower()
    tokens = t.split()
    if any(tok in BLACKLIST_TERMS for tok in tokens):
        return True
    for pat in BLACKLIST_PATTERNS:
        if re.search(pat, t, flags=re.IGNORECASE):
            return True
    return False

def _apply_blacklist(spans: List[str]) -> List[str]:
    """Filter spans by blacklist; always returns a list."""
    if not spans:
        return []
    kept = []
    for s in spans:
        if not s:
            continue
        if _span_contains_blacklist(s):
            continue
        kept.append(s)
    return kept


# spaCy + NP extraction utilities
_SPACY_NLP = None

FORBIDDEN_PRONOUNS = {
    "this","it","that","those","these","their","his","her","its",
    "another","other","my","your","they","our"
}
MONTH_WORDS = {
    "january","february","march","april","may","june","july",
    "august","september","october","november","december",
    "jan","feb","mar","apr","jun","jul","aug","sep","sept","oct","nov","dec"
}
YEAR_REGEX = re.compile(r"\b(19|20)\d{2}\b")
URL_REGEX  = re.compile(r"(https?://|www\.)", re.IGNORECASE)

def _ensure_spacy(strict: bool = True):
    """
    Load spaCy English pipeline for robust POS/NER.
    If strict=True and model is not available, raise RuntimeError.
    """
    global _SPACY_NLP
    if _SPACY_NLP is None:
        try:
            import spacy
            _SPACY_NLP = spacy.load("en_core_web_sm")
            log_info("[spaCy] en_core_web_sm loaded.")
        except Exception as e:
            _SPACY_NLP = None
            msg = f"spaCy 'en_core_web_sm' not available. Install with: python -m spacy download en_core_web_sm. Detail: {e}"
            if strict:
                raise RuntimeError(msg)
            else:
                log_info(msg)

def _noun_phrases_spacy(text: str) -> List[str]:
    """Extract noun phrases using spaCy noun_chunks; fallback to POS-based contiguous chunks."""
    _ensure_spacy(strict=True)
    doc = _SPACY_NLP(text)
    nps = [chunk.text for chunk in doc.noun_chunks]
    if nps:
        return nps
    # POS fallback with spaCy info (within spaCy context)
    buf, out = [], []
    for tok in doc:
        if tok.pos_ in ("NOUN", "PROPN", "ADJ", "DET"):
            buf.append(tok.text)
        else:
            if buf:
                out.append(" ".join(buf))
                buf = []
    if buf:
        out.append(" ".join(buf))
    return out

def _extract_noun_phrases(text: str) -> List[str]:
    """Main NP extractor (spaCy required)."""
    if not text:
        return []
    return _noun_phrases_spacy(text)

def _sanitize_np(np_text: str) -> str:
    """
    Remove blacklist terms, pronouns, month/year/URL tokens from inside NP.
    Also remove regex patterns and strip punctuation.
    """
    if not np_text:
        return ""
    t = np_text.strip()
    for pat in BLACKLIST_PATTERNS:
        t = re.sub(pat, "", t, flags=re.IGNORECASE)

    toks = []
    for w in t.split():
        wl = w.lower()
        if (wl in BLACKLIST_TERMS or
            wl in FORBIDDEN_PRONOUNS or
            wl in MONTH_WORDS or
            URL_REGEX.search(w) or
            YEAR_REGEX.search(w)):
            continue
        toks.append(w)
    t = " ".join(toks).strip(" ,;:-")
    return t

def _choose_best_np(np_list: List[str]) -> str:
    """Pick a single NP to keep 1:1 edges. Strategy: longest by token count then chars."""
    if not np_list:
        return ""
    cleaned = [_sanitize_np(x) for x in np_list]
    cleaned = [c for c in cleaned if c]
    if not cleaned:
        return ""
    cleaned.sort(key=lambda s: (len(s.split()), len(s)), reverse=True)
    return cleaned[0]

def _refine_span_to_np_or_original(span_text: str) -> str:
    """
    Turn a raw span into its best noun-phrase version after sanitization.
    If no NP remains, return the original span to preserve the edge.
    """
    nps = _extract_noun_phrases(span_text)
    best = _choose_best_np(nps)
    return best if best else span_text.strip()

def _is_excluded_span(text: str) -> bool:
    """
    Return True if span should be excluded by user rules:
    - Person name or location (spaCy NER)
    - Forbidden pronouns/demonstratives
    - Year or month
    - URL
    """
    t = text.strip()
    if not t:
        return True
    if URL_REGEX.search(t):
        return True
    toks = [w.lower() for w in t.split()]
    if any(w in FORBIDDEN_PRONOUNS for w in toks):
        return True
    if YEAR_REGEX.search(t):
        return True
    if any(w in MONTH_WORDS for w in toks):
        return True

    _ensure_spacy(strict=True)
    doc = _SPACY_NLP(t)
    if any(ent.label_ in ("PERSON", "GPE", "LOC") for ent in doc.ents):
        return True

    return False

def _is_noun_phrase(text: str) -> bool:
    """
    Return True if the entire span looks like a noun phrase.
    spaCy POS check: reject VERB/AUX/ADV/PRON; require at least one NOUN/PROPN.
    """
    t = text.strip()
    if not t:
        return False

    _ensure_spacy(strict=True)
    doc = _SPACY_NLP(t)
    has_noun_like = False
    for token in doc:
        pos = token.pos_
        if pos in ("VERB", "AUX", "ADV", "PRON"):
            return False
        if pos in ("NOUN", "PROPN"):
            has_noun_like = True
    return has_noun_like

def _filter_np_spans(spans: List[str]) -> List[str]:
    """
    Keep only spans that:
    - are noun phrases (by _is_noun_phrase)
    - are NOT excluded by user rules (_is_excluded_span)
    """
    if not spans:
        return []
    out = []
    for s in spans:
        if not s:
            continue
        if _is_excluded_span(s):
            continue
        if _is_noun_phrase(s):
            out.append(s)
    return out


# OpenAI API filter: use build_flag_system_prompt() to flag NP
def build_flag_system_prompt() -> str:
    """
    System prompt for flagging unique candidate phrases:
    The model decides whether each candidate_text is included (flag = 1) or excluded (flag = 0) based on predefined rules.
    """
    text = (
        "You assist with selecting variable names from climate-related documents.\n"
        "You receive short noun phrases (candidate_text) and must decide whether each phrase "
        "should be INCLUDED (flag = 1) as a meaningful variable, or EXCLUDED (flag = 0).\n\n"
        "Inclusion rules (flag = 1):\n"
        "- Include reasonably specific variables or phenomena related to:\n"
        "  (a) natural hazards, climate or ecosystem states or changes"
        "    (e.g., heatwave, drought, flood, sea-level rise, crop yield, crop production, biodiversity, coastal erosion, desertification, soil moisture deficit, temperature anomaly, ocean acidification, land use change, thawing permafrost, ice sheet disintegration, changes in atmospheric circulation),\n"
        "  (b) social outcomes and socio-economic conditions"
        "    (e.g., mortality, heat-related mortality, morbidity, hospital admission, GDP, undernutrition, displacement, migration, resettlement, unemployment, labour productivity, labor demand, poverty, inequality, food insecurity, water insecurity, school attendance, learning loss, mental health impacts, social conflict, livelihood),\n"
        "  (c) concrete name of adaptation or mitigation policies, interventions, or actions"
        "    (e.g., social safety net, adaptive social protection, cash transfer program, insurance scheme, disaster risk financing, early warning system, flood protection infrastructure, irrigation system, cooling center, air conditioning, green infrastructure, emission trading scheme, carbon tax, seawall).\n"
        "- Include other specific variables"
        "    (e.g., tourism, recreation, resilience, hydropower) \n"
        "\n"
        "Exclusion rules (flag = 0):\n"
        "- Exclude broad concepts / abstract nouns that are too generic without clear subject or object / generic nouns without modifiers \n"
        "- Examples to be excluded: adaptation, maladaptation, adaptation plan, adaptation action, anticipatory action, adaptation limit, economic loss, non-economic loss, climate service, extreme weather, climate variability, fire risk, climate change, climate change impact, global warming, gwl, climate shock, disturbance, environmental change, sustainability, sustainable development, human health, ecosystems, developing country, previous work, hazard, disease, disaster, study, results, land, grassland, savanna, forest, trees, people, households, population, area, region, port, delta, rain, aedes, justice, conservation, exposure, phenology, intervention, vulnerability, age, abundance, environment, agriculture, productivity, capita, debt, cost, risk, injury, action, incidence, elevation, decline, shock, protection, cooperation, threats, consumption, deaths, policies, impacts, issues, challenges, opportunities, diversity, diversification, business, disease, market, preparedness, war, insecurity, price.\n"
        "\n"
        "Output format:\n"
        "- Always respond with a single JSON object with the key 'results'.\n"
        "- 'results' must be a list of objects, each with:\n"
        "    - 'candidate_id': the id provided in the prompt,\n"
        "    - 'flag': 1 if the phrase should be included, 0 otherwise.\n"
        "Example output:\n"
        "{\n"
        '  \"results\": [\n'
        '    {\"candidate_id\": 123, \"flag\": 1},\n'
        '    {\"candidate_id\": 124, \"flag\": 0}\n'
        "  ]\n"
        "}\n"
        "Do not include any explanation text. Return only valid JSON."
    )
    return text

def _openai_flag_candidates(candidates: List[Dict]) -> Dict[int, int]:
    """
    Call OpenAI Chat Completions API and return {candidate_id: flag(0|1)}.
    `candidates` must be a list like: [{"candidate_id": 1, "candidate_text": "heatwave"}, ...]
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        # No key -> treat as all 0 (excluded) to be conservative
        return {}

    endpoint = "https://api.openai.com/v1/chat/completions"
    model = getattr(config, "OPENAI_MODEL", "gpt-5.2")  # set in config.py

    system_prompt = build_flag_system_prompt()

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps({
                    "candidates": candidates
                }, ensure_ascii=False)
            },
        ],
        "temperature": 0.0,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        results = parsed.get("results", [])
        out = {}
        for item in results:
            cid = int(item.get("candidate_id"))
            flag = int(item.get("flag", 0))
            out[cid] = flag
        return out
    except Exception as e:
        log_info(f"[OpenAI] filter failed: {e}")
        return {}


# BIO span utilities
def _extract_spans_from_bio(tokens: List[str], tags: List[str]) -> Tuple[List[str], List[str]]:
    """Extract contiguous spans for CAUSE and EFFECT based on BIO tags."""
    causes, effects = [], []
    cur, cur_type = [], None
    for w, t in zip(tokens, tags):
        if t.startswith("B-"):
            if cur:
                if cur_type == "CAUSE":
                    causes.append(" ".join(cur))
                elif cur_type == "EFFECT":
                    effects.append(" ".join(cur))
                cur = []
            cur_type = t.split("-", 1)[1]
            cur = [w]
        elif t.startswith("I-") and cur_type == t.split("-", 1)[1]:
            cur.append(w)
        else:
            if cur:
                if cur_type == "CAUSE":
                    causes.append(" ".join(cur))
                elif cur_type == "EFFECT":
                    effects.append(" ".join(cur))
                cur = []
                cur_type = None
    if cur:
        if cur_type == "CAUSE":
            causes.append(" ".join(cur))
        elif cur_type == "EFFECT":
            effects.append(" ".join(cur))
    return causes, effects

def _pair_spans(causes: List[str], effects: List[str]) -> List[Tuple[str, str]]:
    """Simple pairing: zip in order."""
    pairs = []
    n = min(len(causes or []), len(effects or []))
    for i in range(n):
        pairs.append((causes[i], effects[i]))
    return pairs

def _has_causal_marker(text: str) -> bool:
    """Check for explicit causal markers (metadata only)."""
    t = text.lower()
    for p in getattr(config, "CAUSAL_PATTERNS", []):
        if re.search(p, t):
            return True
    return False


# Inference (use ClimateBERT-based features if CRF is loaded)
def infer_spans(sentences_causal_jsonl: Path, crf_model_path: Optional[Path], out_edges_jsonl: Path):
    """
    Infer cause/effect spans. If CRF exists, use ClimateBERT-based features; otherwise rule-based fallback.
    Feature extraction uses content-length based chunking to avoid exceeding positional embedding limits.
    Pipeline:
      1) BIO spans (CRF or rule-based)
      2) Blacklist & exclusion filtering
      3) NP refinement (best NP or original)
      4) OpenAI flag filter (climate-related only)
      5) Pairing & edge emission
    """
    set_global_seed(seed=getattr(config, "GLOBAL_SEED", 42))
    rows = read_jsonl(sentences_causal_jsonl)
    edges = []

    # Try loading CRF model
    crf = None
    if crf_model_path and crf_model_path.exists():
        with crf_model_path.open("rb") as f:
            crf = pickle.load(f)
        log_info(f"[infer_spans] loaded CRF from {crf_model_path}")
    else:
        log_info("[infer_spans] CRF not provided; using rule-based fallback when possible.")

    for r in rows:
        if int(r.get("causal_pred", 0)) != 1:
            continue

        text = r.get("text", "")
        doc_id = r.get("doc_id")
        page = r.get("page")
        sent_id = r.get("sent_id")

        if not text.strip():
            continue

        if crf is None:
            pairs = _rule_based_spans(text)
            for k, (cause, effect) in enumerate(pairs):
                edges.append({
                    "edge_id": f"{sent_id}_e{k}",
                    "doc_id": doc_id,
                    "page": page,
                    "source_sent_id": sent_id,
                    "target_sent_id": sent_id,
                    "source_text": cause,
                    "target_text": effect,
                    "explicit": True,
                    "intra_sentence": True,
                    "link_type": "sentence",
                    "confidence": float(r.get("causal_confidence", 0.5)),
                })
            continue

        # CRF-based
        tokens = text.split()
        feats, kept_tokens = _sent2features_with_bert(tokens)
        if not feats:
            continue

        pred_tags = crf.predict_single(feats)
        cause_spans, effect_spans = _extract_spans_from_bio(kept_tokens, pred_tags)

        # 1) Blacklist & exclusion
        cause_spans  = _apply_blacklist(cause_spans)
        effect_spans = _apply_blacklist(effect_spans)

        cause_spans  = [s for s in cause_spans  if not _is_excluded_span(s)]
        effect_spans = [s for s in effect_spans if not _is_excluded_span(s)]

        if not cause_spans and not effect_spans:
            continue

        # 2) NP refinement (best NP; fallback to original)
        refined_causes  = [_refine_span_to_np_or_original(s) for s in cause_spans]
        refined_effects = [_refine_span_to_np_or_original(s) for s in effect_spans]

        # 3) NP-only filter
        refined_causes  = _filter_np_spans(refined_causes)
        refined_effects = _filter_np_spans(refined_effects)

        if not refined_causes or not refined_effects:
            # Conservative: skip if either side empty
            continue

        # 4) OpenAI flag filter (climate related)
        cand_list = []
        idx_map_cause = {}
        idx_map_effect = {}
        cid = 1
        for s in refined_causes:
            idx_map_cause[cid] = s
            cand_list.append({"candidate_id": cid, "candidate_text": s})
            cid += 1
        for s in refined_effects:
            idx_map_effect[cid] = s
            cand_list.append({"candidate_id": cid, "candidate_text": s})
            cid += 1

        flags = _openai_flag_candidates(cand_list)

        # Keep only flag==1
        filtered_causes  = [text for cid, text in idx_map_cause.items() if flags.get(cid, 0) == 1]
        filtered_effects = [text for cid, text in idx_map_effect.items() if flags.get(cid, 0) == 1]

        if not filtered_causes or not filtered_effects:
            continue

        pairs = _pair_spans(filtered_causes, filtered_effects)

        for k, (cause, effect) in enumerate(pairs):
            edges.append({
                "edge_id": f"{sent_id}_e{k}",
                "doc_id": doc_id,
                "page": page,
                "source_sent_id": sent_id,
                "target_sent_id": sent_id,
                "source_text": cause,
                "target_text": effect,
                "explicit": _has_causal_marker(text),
                "intra_sentence": True,
                "link_type": "sentence",
                "confidence": float(r.get("causal_confidence", 0.5)),
            })

    write_jsonl(edges, out_edges_jsonl)
    log_info(f"Wrote intra-sentence edges: {out_edges_jsonl} (edges={len(edges)})")


# CLI
if __name__ == "__main__":
    # python -m src.stage2.span_extraction_crf <sentences_causal_jsonl> <out_edges_jsonl> [crf_model_path]
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.stage2.span_extraction_crf <sentences_causal_jsonl> <out_edges_jsonl> [crf_model_path]")
        sys.exit(1)
    crf_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    infer_spans(Path(sys.argv[1]), crf_path, Path(sys.argv[2]))
