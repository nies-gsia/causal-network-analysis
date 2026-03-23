# Extract text from PDFs into page-level JSONL.

import json
from pathlib import Path

import fitz # PyMuPDF

from . import config


def extract_pdfs_to_pages(input_dir, output_path):
    """
    Extract page-level text from all PDF files in input directory and save as JSON Lines (JSONL).
    Each line will be {"doc_id": str, "page": int, "text": str}.
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(input_dir.glob("*.pdf"))

    with output_path.open("w", encoding="utf-8") as f_out:
        for pdf_index, pdf_path in enumerate(pdf_files):
            print(f"extracting document... {pdf_index+1}/{len(pdf_files)}", flush=True)
            doc_id = f"doc_{pdf_index:04d}" # zero padding
            doc = fitz.open(pdf_path)
            for page_number in range(len(doc)):
                page = doc.load_page(page_number)
                text = page.get_text("text")
                record = {
                    "doc_id": doc_id,
                    "page": int(page_number + 1),
                    "text": text,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            doc.close()

    print(f"Saved page-level text to {output_path}")


if __name__ == "__main__":
    extract_pdfs_to_pages()