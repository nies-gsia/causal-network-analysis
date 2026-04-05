# Split page-level text into sentences and attach metadata.

import re
from pathlib import Path

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

def _split_sentences(text: str):
    # Use regex from config to split into sentences
    text = re.sub(r"\s+", " ", text.strip())
    parts = re.split(config.SENTENCE_SPLIT_REGEX, text)
    # Filter short sentences
    sents = [s for s in parts if len(s.split()) >= config.MIN_SENT_WORDS]
    return sents

def pages_jsonl_to_sentences_jsonl(pages_jsonl_path: Path, out_sentences_path: Path):
    # Convert page JSONL to sentence JSONL with metadata
    pages = read_jsonl(pages_jsonl_path)
    records = []
    for page in pages:
        doc_id = page["doc_id"]
        page_no = page["page"]
        text = page.get("text", "")
        sents = _split_sentences(text)
        for i, s in enumerate(sents):
            rec = {
                "doc_id": doc_id,
                "page": page_no,
                "section": None, # optional hook to add section titles later
                "chunk_id": f"{doc_id}_p{page_no}_c0",
                "sent_id": f"{doc_id}_p{page_no}_c0_s{i}",
                "text": s
            }
            records.append(rec)
    write_jsonl(records, out_sentences_path)
    log_info(f"Wrote sentences JSONL: {out_sentences_path} (records={len(records)})")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.preprocess.sentence_segmentation <pages_jsonl> <out_sentences_jsonl>")
        sys.exit(1)
    pages_jsonl_to_sentences_jsonl(Path(sys.argv[1]), Path(sys.argv[2]))
