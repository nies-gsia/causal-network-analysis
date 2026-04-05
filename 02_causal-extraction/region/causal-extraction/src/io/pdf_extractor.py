# Page-level text extraction from PDFs using PyMuPDF (fitz).
# Produces page JSONL records with doc_id, page, text, and simple flags.

import re
from pathlib import Path
import fitz  # PyMuPDF

from src import config
from src.utils.io_utils import write_jsonl
from src.utils.logging_utils import log_info

# def _is_heading_like(text: str):
#     # Heuristic: all uppercase and no sentence-ending punctuation, or short fragment
#     t = text.strip()
#     if not t:
#         return False
#     if t.isupper() and not re.search(r"[\.!\?]$", t):
#         return True
#     # If the number of words is very small and ends without punctuation
#     words = t.split()
#     if len(words) <= 4 and not re.search(r"[\.!\?]$", t):
#         return True
#     return False

# def _is_bullet_like(text: str):
#     # Heuristic: starts with common bullet markers or numbering
#     return bool(re.match(r"^(\-|\*|•|\d+\.)\s+", text.strip()))

def extract_pdf_pages(pdf_path: Path, doc_id: str):
    # Yield page-level dicts: doc_id, page, text, is_heading?, is_bullet?
    doc = fitz.open(str(pdf_path))
    for page_idx in range(doc.page_count):
        page = doc.load_page(page_idx)
        pdict = page.get_text(config.PDF_TEXT_MODE)
        blocks = pdict.get("blocks", [])
        spans_text = []
        for b in blocks:
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    txt = s.get("text", "")
                    if txt:
                        spans_text.append(txt)
        page_text = re.sub(r"\s+", " ", " ".join(spans_text)).strip()
        # is_heading = _is_heading_like(page_text[:120])  # check beginning snippet
        # is_bullet = _is_bullet_like(page_text[:20])     # check beginning snippet
        yield {
            "doc_id": doc_id,
            "page": page_idx + 1,
            "text": page_text
            # "is_heading": is_heading,
            # "is_bullet": is_bullet
        }

def pdf_to_pages_jsonl(pdf_path: Path, out_jsonl_path: Path):
    # Extract all pages from a single PDF and write JSONL
    doc_id = pdf_path.stem
    records = list(extract_pdf_pages(pdf_path, doc_id))
    write_jsonl(records, out_jsonl_path)
    log_info(f"Wrote pages JSONL: {out_jsonl_path} (records={len(records)})")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.io.pdf_extractor <pdf_path> <out_jsonl_path>")
        sys.exit(1)
    pdf_to_pages_jsonl(Path(sys.argv[1]), Path(sys.argv[2]))
