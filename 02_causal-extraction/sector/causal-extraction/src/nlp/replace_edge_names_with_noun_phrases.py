"""
Extract noun phrases via spaCy, filter noises, and replace source_text/target_text in edges JSONL files.
Supports single-file processing and batch processing over a directory.
"""  

import argparse  # For command-line argument parsing.
import json  # For JSON serialization and deserialization.
import re  # For regular expressions used in noise detection.
from pathlib import Path  # For robust filesystem path handling on any OS.
from typing import List  # For type hints indicating list structures.

import spacy  # For NLP processing (tokenization, POS, NER, noun chunks).
from spacy.tokens import Span  # For type hints referring to spaCy Span objects.


# JSONL I/O helpers
def read_jsonl(path: Path) -> List[dict]:
    """Read a JSONL file and return a list of dict records."""  # Docstring explaining function purpose.
    records: List[dict] = []  # Initialize an empty list to store JSON objects.
    with path.open("r", encoding="utf-8") as f:  # Open the input file with UTF-8 encoding.
        for line in f:  # Iterate line-by-line because JSONL is one JSON object per line.
            line = line.strip()  # Strip trailing newline and extra spaces.
            if not line:  # Skip empty lines gracefully.
                continue  # Continue to next line without parsing.
            records.append(json.loads(line))  # Parse JSON text into a dict and append to the list.
    return records  # Return the list of parsed records.


def write_jsonl(path: Path, records: List[dict]) -> None:
    """Write a list of dicts to a JSONL file (one JSON object per line)."""  # Docstring explaining output.
    path.parent.mkdir(parents=True, exist_ok=True)  # Ensure the parent directory exists before writing.
    with path.open("w", encoding="utf-8") as f:  # Open the target file for writing with UTF-8 encoding.
        for rec in records:  # Iterate through all records to write.
            f.write(json.dumps(rec, ensure_ascii=False))  # Serialize dict to JSON string preserving Unicode chars.
            f.write("\n")  # Write a newline to separate JSON objects.


# Noise patterns / determiner handling
# Determiners and demonstratives to strip from the beginning of noun phrases.  # Explain the purpose of the set.
DET_STRIP_SET = {
    "the", "a", "an",
    "this", "that", "these", "those",
    "other", "another",
    "its", "his", "her", "my", "our", "their"
}  # Lowercased forms for case-insensitive comparison.

# Regex pattern to detect any occurrence of 'et al' (with optional spaces).  # Explain the pattern function.
ET_AL_RE = re.compile(r"\bet\s*al\b", re.IGNORECASE)  # Case-insensitive regex matching 'et al' sequences.

# Regex pattern to detect URLs or DOI prefixes quickly.  # Explain noise detection for links and DOIs.
HTTP_DOI_RE = re.compile(r"\b(https?://|doi:)", re.IGNORECASE)  # Matches http/https links or 'doi:' prefix.

YEAR_RE = re.compile(r"\b20\d{2}\b")  # Matches years like 2010-2099 explicitly.

# Noun phrase extraction pipeline
def contains_unwanted_entity(span: Span) -> bool:
    """Return True if the span overlaps unwanted entities: DATE, TIME, PERSON, GPE, LOC."""  # Docstring on entity filtering.
    for ent in span.doc.ents:  # Iterate all named entities recognized by spaCy in the document.
        if ent.start < span.end and span.start < ent.end:  # Check token index overlap between entity and span.
            if ent.label_ in {"DATE", "TIME", "PERSON", "GPE", "LOC"}:  # Specify entity types to exclude.
                return True  # Return True because unwanted entity label was found overlapping.
    return False  # Return False when no unwanted entity overlaps are detected.


def strip_leading_determiners(span: Span) -> Span:
    """Strip leading determiners/demonstratives/possessives from a noun chunk span."""  # Docstring explaining function purpose.
    start = span.start  # Initialize start boundary index at the beginning of the span.
    end = span.end  # Keep the original end boundary index of the span.
    while start < end:  # Iterate until start reaches end or a content token is found.
        tok = span.doc[start]  # Access the token at the current start index.
        txt = tok.text.lower()  # Lowercase the token text for comparisons.
        if txt in DET_STRIP_SET or tok.pos_ == "DET":  # Strip determiners via set membership or POS tag.
            start += 1  # Move start forward to drop the determiner token.
            continue  # Continue to check if next token is also a determiner.
        if tok.pos_ == "PRON" and tok.dep_ == "poss":  # Strip possessive pronouns (e.g., 'his', 'their').
            start += 1  # Move start forward when a possessive pronoun is detected.
            continue  # Continue stripping leading possessives if present.
        break  # Break the loop when a non-determiner/pronoun token is encountered.
    return span.doc[start:end]  # Return a new span constructed from updated start and original end.


def clean_phrase_text(text: str) -> str:
    """Normalize whitespace and trim surrounding punctuation from phrase text."""  # Docstring explaining cleaning steps.
    text = re.sub(r"\s+", " ", text).strip()  # Collapse multiple whitespace into single spaces and strip edges.
    text = re.sub(r'^[\s\.,;:()\[\]{}"\'-]+', "", text)  # Trim leading punctuation characters.
    text = re.sub(r'[\s\.,;:()\[\]{}"\'-]+$', "", text)  # Trim trailing punctuation characters.
    return text  # Return the cleaned phrase text.



def is_noise_phrase(span: Span) -> bool:
    """Return True if span text matches any noise rule (et al, http/doi, numeric, unwanted NER, year)."""  # Update docstring.
    text = span.text  # Extract span text for regex evaluation.

    # Discard if the phrase contains a 20xx year like 2014, 2020, etc.
    if YEAR_RE.search(text):  # Explicit check for year-like tokens.
        return True  # Treat phrases containing year as noise.
    if ET_AL_RE.search(text):  # Check for 'et al' anywhere in the phrase.
        return True
    if HTTP_DOI_RE.search(text):  # Check for hyperlinks or DOI markers.
        return True
    for tok in span:
        if tok.pos_ == "NUM" or tok.like_num:  # Discard any phrase containing numeric tokens.
            return True
    if contains_unwanted_entity(span):  # DATE/TIME/PERSON/GPE/LOC overlap is unwanted.
        return True
    return False



import re  # Ensure re is imported at top-level.

def is_only_year_like(text: str) -> bool:
    """Return True when the text contains only a 20xx year or a 20xx–20xx year range, allowing punctuation/spaces."""
    if not text:
        return False

    s = text.strip()

    # If there are any alphabetic letters (A-Z or other Unicode letters), it's not year-only.
    # This prevents cases like '2014 report' from being treated as year-only.
    if any(ch.isalpha() for ch in s):
        return False

    # Normalize by removing common whitespace characters.
    # Do not remove digits yet; we want to inspect separators.
    # Keep punctuation to check that the content is only digits + separators.
    # Define allowed separator/punctuation characters commonly found around years/ranges.
    allowed_separators = set(" \t\r\n-–—_/|.;:,()[]{}'\"")  # Include various dashes and separators.

    # If any character is neither a digit nor an allowed separator, it's not year-only.
    for ch in s:
        if not (ch.isdigit() or ch in allowed_separators):
            return False

    # Extract all 4-digit year tokens in 2000–2099 (supports half/full-width digits via ch.isdigit()).
    years = re.findall(r"20\d{2}", s)

    # If at least one 20xx year is present and the string consists only of digits + separators,
    # then we treat it as "year-only info".
    if not years:
        return False

    # Additional strictness: ensure that removing the year tokens leaves only separators/spaces.
    # Replace each matched year with an empty string and check remaining chars.
    remaining = s
    for y in years:
        remaining = remaining.replace(y, "")
    # If remaining is only separators/spaces (no digits or letters), it's year-only.
    # Also allow multiple separators concatenated.
    if all((ch in allowed_separators) for ch in remaining):
        return True

    return False



def extract_noun_phrases(nlp: spacy.language.Language, text: str) -> List[str]:
    """Extract cleaned noun phrases from text using spaCy noun_chunks with filters."""  # Docstring explaining extraction.
    if not text or not text.strip():  # Handle empty or whitespace-only text early.
        return []  # Return empty list when no usable text is provided.
    doc = nlp(text)  # Run spaCy pipeline to obtain Doc with tokens, NER, and noun_chunks.
    phrases: List[str] = []  # Prepare a list to collect cleaned noun phrases.
    for chunk in doc.noun_chunks:  # Iterate base noun phrases recognized by spaCy.
        stripped = strip_leading_determiners(chunk)  # Remove leading determiners/pronouns from the chunk.
        if stripped.text.strip() == "":  # Skip if stripping resulted in an empty phrase.
            continue  # Move to the next chunk.
        if is_noise_phrase(stripped):  # Apply noise filters to the current span.
            continue  # Discard noisy chunks and continue.
        cleaned = clean_phrase_text(stripped.text)  # Normalize spaces and trim punctuation from phrase text.
        if not cleaned:  # Check that the cleaned phrase is not empty.
            continue  # Skip adding empty phrases.
        phrases.append(cleaned)  # Append the cleaned phrase to the result list.
    phrases = list(dict.fromkeys(phrases))  # Deduplicate phrases while preserving order via dict trick.
    return phrases  # Return the final list of cleaned noun phrases.


def choose_replacement_from_phrases(phrases: List[str], original_text: str, join_all: bool = False) -> str:
    """Choose replacement: longest NP or join all; fallback to original if none found."""  # Docstring describing selection policy.
    if not phrases:  # If no candidate phrases after filtering.
        return original_text  # Keep original text unchanged to avoid losing information.
    if join_all:  # If joining all phrases is requested.
        return " ; ".join(phrases)  # Join phrases with semicolons for readability.
    return max(phrases, key=len)  # Choose the longest phrase by character length.


# Single-file processing (edges only)
def process_edges(edges_in: Path, edges_out: Path, nlp: spacy.language.Language, join_all: bool = False) -> None:
    """Read edges JSONL, replace source_text/target_text with noun phrase(s), and write output."""  # Docstring on edges processing.
    edges = read_jsonl(edges_in)  # Read the entire edges JSONL file into memory.
    processed: List[dict] = []  # Prepare a list to hold modified edge records.
    for rec in edges:  # Iterate each edge record from the input file.
        src_original = rec.get("source_text", "")  # Safely fetch source_text (source node string).        
        tgt_original = rec.get("target_text", "")  # Safely fetch target_text (target node string).
        if is_only_year_like(src_original) or is_only_year_like(tgt_original):
            # Do not append this record -> effectively remove the edge from output.  # Explain effect.
            continue
        src_phrases = extract_noun_phrases(nlp, src_original)  # Extract noun phrases from the source text.
        src_replacement = choose_replacement_from_phrases(src_phrases, src_original, join_all=join_all)  # Select replacement string.
        rec["source_text"] = src_replacement  # Update source_text field with the chosen phrase(s).

        tgt_phrases = extract_noun_phrases(nlp, tgt_original)  # Extract noun phrases from the target text.
        tgt_replacement = choose_replacement_from_phrases(tgt_phrases, tgt_original, join_all=join_all)  # Select replacement string.
        rec["target_text"] = tgt_replacement  # Update target_text field with the chosen phrase(s).

        processed.append(rec)  # Append the modified record to the output list.
    write_jsonl(edges_out, processed)  # Write the processed records to the output JSONL file.


# Batch processing over a directory (edges only)
def batch_process_edges_directory(
    edges_in_dir: Path,
    edges_out_dir: Path,
    spacy_model: str = "en_core_web_sm",
    join_all: bool = False,
    suffix: str = "_np",  # Suffix to append before .jsonl for output filenames.
) -> None:
    """Batch-process all *_edges.jsonl in edges_in_dir and write outputs to edges_out_dir."""  # Docstring explaining batch mode.
    try:
        nlp = spacy.load(spacy_model)  # Load the specified spaCy model once for performance.
    except OSError:  # Catch the model-not-found error thrown by spacy.load.
        raise SystemExit(  # Exit with a helpful instruction on model installation.
            f"spaCy model '{spacy_model}' not found. Install via: python -m spacy download {spacy_model}"
        )  # Provide clear guidance for users.

    edges_out_dir.mkdir(parents=True, exist_ok=True)  # Ensure the output directory exists.


    for edges_in in sorted(edges_in_dir.glob("*_edges.jsonl")):  # Glob all edges files matching the pattern.
        base = edges_in.stem  # Get the filename stem without extension (e.g., '..._edges').
        if base.endswith("_edges"):  # Ensure we strip the trailing '_edges' suffix safely.
            base = base[:-len("_edges")]  # Remove the trailing '_edges' part from the stem.
        out_name = f"edge_list_{base}.jsonl"  # Build the output filename with the 'edge_list_' prefix.
        edges_out = edges_out_dir / out_name  # Create the full output path inside the designated output directory.
        print(f"[Edges] {edges_in.name} -> {edges_out.name}")  # Log the mapping from input to output for visibility.
        process_edges(edges_in=edges_in, edges_out=edges_out, nlp=nlp, join_all=join_all)  # Process each file.


# CLI entry point (edges only)
def _cli() -> None:
    """Command-line interface supporting single-file and batch edges processing."""  # Docstring describing CLI behavior.
    parser = argparse.ArgumentParser(description="Replace edge source/target names with spaCy noun phrases.")  # Create CLI parser.

    group = parser.add_mutually_exclusive_group(required=True)  # Create mutually exclusive mode flags.
    group.add_argument("--single", action="store_true",
                       help="Run in single-file mode (requires --edges-in and --edges-out).")  # Flag for single-file mode.
    group.add_argument("--batch", action="store_true",
                       help="Run in batch mode over a directory (requires --edges-in-dir and --edges-out-dir).")  # Flag for batch mode.

    parser.add_argument("--edges-in", type=Path, help="Path to input edges JSONL (single-file mode).")  # Single-file input path.
    parser.add_argument("--edges-out", type=Path, help="Path to output edges JSONL (single-file mode).")  # Single-file output path.

    parser.add_argument("--edges-in-dir", type=Path, help="Directory containing *_edges.jsonl (batch mode).")  # Batch input dir.
    parser.add_argument("--edges-out-dir", type=Path, help="Directory to save processed outputs (batch mode).")  # Batch output dir.
    parser.add_argument("--suffix", type=str, default="_np",
                        help="Suffix added before .jsonl for batch outputs.")  # Output suffix for batch mode.

    parser.add_argument("--spacy-model", type=str, default="en_core_web_sm",
                        help="spaCy model name (e.g., en_core_web_sm or ja_core_news_sm).")  # spaCy model selection.
    parser.add_argument("--join-all", action="store_true",
                        help="Join all noun phrases instead of picking the longest one.")  # Flag to join all NPs.

    args = parser.parse_args()  # Parse command-line arguments into a namespace.

    if args.single:  # Branch when single-file mode is chosen.
        if not (args.edges_in and args.edges_out):  # Validate required inputs for single mode.
            raise SystemExit("In --single mode, provide both --edges-in and --edges-out.")  # Exit with guidance message.
        try:
            nlp = spacy.load(args.spacy_model)  # Load spaCy model in single-file mode.
        except OSError:  # Catch errors if model is missing.
            raise SystemExit(
                f"spaCy model '{args.spacy_model}' not found. Install via: python -m spacy download {args.spacy_model}"
            )  # Exit with helpful instruction.
        process_edges(edges_in=args.edges_in, edges_out=args.edges_out, nlp=nlp, join_all=args.join_all)  # Run single-file processing.
    elif args.batch:  # Branch when batch mode is chosen.
        if not (args.edges_in_dir and args.edges_out_dir):  # Validate required directories for batch mode.
            raise SystemExit("In --batch mode, provide --edges-in-dir and --edges-out-dir.")  # Exit with guidance message.
        batch_process_edges_directory(  # Invoke batch processing over the input directory.
            edges_in_dir=args.edges_in_dir,  # Provide directory where *_edges.jsonl files reside.
            edges_out_dir=args.edges_out_dir,  # Provide directory to store processed outputs.
            spacy_model=args.spacy_model,  # Provide spaCy model name (must be installed).
            join_all=args.join_all,  # Select whether to join all NPs or pick the longest phrase.
            suffix=args.suffix,  # Choose suffix for output filenames (e.g., "_np").
        )  # End batch processing branch.


if __name__ == "__main__":
    _cli()
