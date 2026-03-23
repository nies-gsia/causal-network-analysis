# Convert page-level text into chunk-level and sentence-level JSONL.

import json
import re
from pathlib import Path

import spacy

from . import config

# Load spaCy English model
# Run: python -m spacy download en_core_web_sm
try:
    NLP = spacy.load("en_core_web_sm")
except OSError:
    NLP = None
    print("Warning: spaCy model 'en_core_web_sm' is not installed. Run: python -m spacy download en_core_web_sm")


def simple_normalize_newlines(text):
    """
    Normalize newlines by collapsing multiple newlines and trimming spaces.
    """
    # We convert all newlines into "\n"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse over three newlines into two newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove leading and trailing whitespace
    return text.strip()

def clean_chunk_text(text, patterns):
    """
    Clean chunk text after chunking using regex replacement rules defined in config.CHUNK_CLEAN_REGEXES.
    Each rule is a (pattern, replacement) pair.
    """
    for pattern, repl in patterns:
        text = re.sub(pattern, repl, text)

    return text.strip()
    
def split_into_paragraphs(text, patterns):
    """
    Split text into paragraphs using a list of regex patterns.
    Each regex pattern is a paragraph boundary, such as blank lines or blank lines followed by a bullet.
    """
    import re as _re # to avoid name conflicts
    # Combine all patterns into a single alternation pattern
    # e.g. (?:\n\s*\n)|(?:\n\s*\n\s*•\s*)
    pattern = "|".join(f"(?:{p})" for p in patterns)

    parts = _re.split(pattern, text)
    paragraphs = [p.strip() for p in parts if p.strip()]
    return paragraphs

def split_into_sentences(text, patterns):
    """
    Split text into sentences using a list of regex patterns.
    Each regex pattern is a sentence boundary (e.g., punctuation + space, blank line, bullet, etc.).
    """
    import re as _re

    # Combine all patterns into a single alternation pattern
    pattern = "|".join(f"(?:{p})" for p in patterns)

    parts = _re.split(pattern, text)
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences

def pages_to_chunks(input_path, output_path, max_chunk_chars, min_chunk_chars):
    """
    Read page-level JSONL and split into chunks based on paragraphs and length.
    Each output record will be {"doc_id": str, "page": int, "chunk_id": str, "text": str}
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as f_in, \
            output_path.open("w", encoding="utf-8") as f_out:

        for line in f_in:
            record = json.loads(line)
            doc_id = record["doc_id"]
            page = record["page"]
            text = simple_normalize_newlines(record["text"])

            # Split by paragraph boundaries
            # Use regex patterns from config
            patterns = getattr(config, "PARAGRAPH_SEPARATOR_PATTERNS", [r"\n\s*\n"])
            paragraphs = split_into_paragraphs(text, patterns)

            current = ""
            chunk_index = 0

            for para in paragraphs:
                if not para:
                    continue
                if len(current) == 0:
                    current = para
                elif len(current) + 2 + len(para) <= max_chunk_chars:
                    current = current + "\n\n" + para
                else:
                    # Emit current if length is enough, otherwise merge small ones
                    if len(current) < min_chunk_chars and chunk_index > 0:
                        # Append to previous chunk by simple concatenation
                        pass
                    chunk_id = f"{doc_id}_p{page}_c{chunk_index}"
                    patterns_ = getattr(config, "CHUNK_CLEAN_REGEXES", [])
                    cleaned = clean_chunk_text(current, patterns_)
                    if cleaned:
                        out_record = {
                            "doc_id": doc_id,
                            "page": page,
                            "chunk_id": chunk_id,
                            "text": cleaned,
                        }
                        f_out.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                    chunk_index += 1
                    current = para

            if current:
                chunk_id = f"{doc_id}_p{page}_c{chunk_index}"
                patterns_ = getattr(config, "CHUNK_CLEAN_REGEXES", [])
                cleaned = clean_chunk_text(current, patterns_)
                if cleaned:
                    out_record = {
                        "doc_id": doc_id,
                        "page": page,
                        "chunk_id": chunk_id,
                        "text": cleaned,
                    }
                    f_out.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    print(f"Saved chunk-level text to {output_path}")


def chunks_to_sentences(input_path, output_path):
    """
    Split chunks into sentence-level records using spaCy.
    Each output record will be {"doc_id": str, "page": int, "chunk_id": str, "sent_id": str, "text": str}
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as f_in, \
         output_path.open("w", encoding="utf-8") as f_out:

        for line in f_in:
            record = json.loads(line)
            doc_id = record["doc_id"]
            page = record["page"]
            chunk_id = record["chunk_id"]
            text = record["text"]

            # Use regex-based sentence splitting
            patterns__ = getattr(config, "SENTENCE_SEPARATOR_PATTERNS", [r"(?<=[.!?])\s+"])
            sentences = split_into_sentences(text, patterns__)

            for sent_index, sent_text in enumerate(sentences):
                sent_id = f"{chunk_id}_s{sent_index}"
                out_record = {
                    "doc_id": doc_id,
                    "page": page,
                    "chunk_id": chunk_id,
                    "sent_id": sent_id,
                    "text": sent_text,
                }
                f_out.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    print(f"Saved sentence-level text to {output_path}")


if __name__ == "__main__":
    pages_to_chunks()
    chunks_to_sentences()