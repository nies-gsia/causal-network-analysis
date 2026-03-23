# Extract candidate keyword phrases from chunks using spaCy.

import json
from pathlib import Path
import re
import pandas as pd
import spacy
from tqdm import tqdm
import csv
from . import config

try:
    NLP = spacy.load("en_core_web_sm")
except OSError:
    NLP = None
    print("Warning: spaCy model 'en_core_web_sm' is not installed. Run: python -m spacy download en_core_web_sm")

def is_noise_candidate(phrase, span=None):
    """
    Return True if the candidate phrase is excluded as noise.
    The following are regarded as noise (config flags control some of them):
      - phrases containing any digit
      - phrases matching NOISE_CANDIDATE_REGEXES (URLs, DOIs, dates, etc.)
      - phrases containing "@"
      - phrases that are only determiners, pronouns (this, another, its, etc.)
      - spans without any NOUN/PROPN (if FILTER_DETERMINER_ONLY_PHRASES is True)
      - phrases containing month names (if FILTER_MONTH_NAMES is True)
      - PERSON entities (if FILTER_PERSON_ENTITIES is True)
      - location-related entities (GPE, LOC, FAC, NORP) if FILTER_LOCATION_ENTITIES is True
    """
    if phrase is None:
        return True

    text = phrase.strip()
    if not text:
        return True

    lower_text = text.lower()

    # Exclude any phrase containing digits
    if any(ch.isdigit() for ch in text):
        return True

    # Regex-based noise filters (URLs, DOIs, dates, etc.)
    patterns = getattr(config, "NOISE_CANDIDATE_REGEXES", [])
    for pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True

    # Exclude email-like strings
    if "@" in text:
        return True

    # Exclude phrases that are only determiners, pronouns, etc.
    if getattr(config, "FILTER_DETERMINER_ONLY_PHRASES", False):
        det_list = set(getattr(config, "DETERMINER_TOKENS", []))
        tokens = lower_text.split()

        # All tokens are determiners, pronouns, etc.
        if tokens and all(tok in det_list for tok in tokens):
            return True

        # If span is provided and it has no NOUN, PROPN, treat as noise
        if span is not None:
            if not any(tok.pos_ in ("NOUN", "PROPN") for tok in span):
                return True

    # Exclude phrases that contain month names (e.g., december, march, ...)
    if getattr(config, "FILTER_MONTH_NAMES", False):
        month_list = set(getattr(config, "MONTH_NAME_LIST", []))
        tokens = lower_text.split()
        if any(tok in month_list for tok in tokens):
            return True

    # Named entity based filters (PERSON, locations)
    if span is not None:
        # PERSON entities (author names, personal names, etc.)
        if getattr(config, "FILTER_PERSON_ENTITIES", False):
            if any(tok.ent_type_ == "PERSON" for tok in span):
                return True

        # Location-like entities: GPE (countries, cities), LOC, FAC, NORP
        if getattr(config, "FILTER_LOCATION_ENTITIES", False):
            if any(tok.ent_type_ in ("GPE", "LOC", "FAC", "NORP") for tok in span):
                return True

    return False

def extract_candidates_from_chunks(input_path, output_path):
    """
    Read chunk-level JSONL and extract candidate phrases (noun chunks).
    Append rows to a CSV file: doc_id, page,chunk_id, candidate_text
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Count total lines for tqdm
    with input_path.open("r", encoding="utf-8") as f_in:
        total_lines = sum(1 for _ in f_in)

    # Actual processing with tqdm(total=...)
    with input_path.open("r", encoding="utf-8") as f_in, \
            output_path.open("w", encoding="utf-8", newline="") as f_out:

        # Be explicit about quoting to avoid environment-dependent defaults
        writer = csv.writer(f_out, quoting=csv.QUOTE_MINIMAL, escapechar="\\")
        writer.writerow(["doc_id", "page", "chunk_id", "candidate_text"])

        for line in tqdm(f_in, desc="Extracting candidates", total=total_lines):
            rec = json.loads(line)
            doc_id = rec["doc_id"]
            page = rec["page"]
            chunk_id = rec["chunk_id"]
            text = rec["text"]

            doc = NLP(text)

            for np in doc.noun_chunks:
                phrase = np.text.strip()
                if len(phrase) < config.MIN_CANDIDATE_LEN:
                    continue
                if len(phrase) > config.MAX_CANDIDATE_LEN:
                    continue
                token_count = len(phrase.split())
                if token_count < config.MIN_CANDIDATE_TOKENS:
                    continue
                if token_count > config.MAX_CANDIDATE_TOKENS:
                    continue

                # Custom noise filter
                if is_noise_candidate(phrase, np):
                    continue

                # Sanitize phrase to avoid CSV escaping issues
                safe_phrase = phrase

                # Convert newline and comma into whitespace, and remove double quote
                safe_phrase = re.sub(r"[\r\n,]", " ", safe_phrase)
                safe_phrase = re.sub(r'"', "", safe_phrase)
                
                # Remove "- " (e.g., cli- mate --> climate)
                safe_phrase = re.sub(r"-\s+", "", safe_phrase)
                
                # Remove leading and trailing whitespace 
                safe_phrase = safe_phrase.strip()
                
                # Remove "("
                safe_phrase = re.sub(r"^\s*\(\s*", "", safe_phrase)

                # Remove this, their, these, those, that, its, the, an, a, my, his, her, our, other, another
                safe_phrase = re.sub(r"^\s*(?:this|their|these|those|that|its|the|an|a|my|his|her|our|other|another)\s+", "", safe_phrase, flags=re.IGNORECASE)

                if not safe_phrase:
                    continue

                try:
                    # Try to write this candidate; if CSV raises, skip this one
                    writer.writerow([doc_id, page, chunk_id, safe_phrase])
                except Exception as e:
                    # Log and skip the problematic candidate
                    print(
                        "Skipping problematic candidate:",
                        f"doc_id={doc_id}, page={page}, chunk_id={chunk_id}",
                        f"phrase={repr(safe_phrase)}",
                        f"error={e}",
                    )
                    continue

    print(f"Saved raw candidates to {output_path}")


if __name__ == "__main__":
    extract_candidates_from_chunks()