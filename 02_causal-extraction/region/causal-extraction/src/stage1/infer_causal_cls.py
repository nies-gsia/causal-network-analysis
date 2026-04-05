# Inference for causal sentence classification using trained Stage1 model.

from pathlib import Path
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src import config
from src.utils.io_utils import read_jsonl, write_jsonl
from src.utils.logging_utils import log_info

def infer_stage1(sentences_jsonl_path: Path, model_dir: Path, out_jsonl_path: Path):
    # Load sentences and apply causal classifier; keep all sentences with preds and confidences
    rows = read_jsonl(sentences_jsonl_path)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    outputs = []
    for r in rows:
        text = r.get("text", "")
        enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=config.MAX_SEQ_LEN)
        with np.errstate(divide="ignore"):
            logits = model(**enc).logits.detach().cpu().numpy()[0]
        pred = int(np.argmax(logits))
        conf = float(np.max(_softmax(logits)))
        rr = dict(r)
        rr["causal_pred"] = pred
        rr["causal_confidence"] = conf
        outputs.append(rr)

    write_jsonl(outputs, out_jsonl_path)
    log_info(f"Wrote Stage1 predictions: {out_jsonl_path} (records={len(outputs)})")

def _softmax(logits):
    # Compute softmax for confidence
    x = logits - np.max(logits)
    exps = np.exp(x)
    return exps / np.sum(exps)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.stage1.infer_causal_cls <sentences_jsonl> <out_predictions_jsonl>")
        sys.exit(1)
    infer_stage1(Path(sys.argv[1]), config.STAGE1_MODEL_DIR, Path(sys.argv[2]))
