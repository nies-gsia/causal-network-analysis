
# Fine-tune ClimateBERT for binary causal sentence classification.

from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

from src import config
from src.utils.io_utils import read_jsonl
from src.utils.logging_utils import log_info
from src.stage1.eval_outputs import save_metrics_and_plots
from src.utils.repro import set_global_seed


def _load_text_label_dataset(jsonl_path: Path, text_key="text", label_key="weak_label"):
    # Load JSONL into Hugging Face Dataset with "text" and "label"
    rows = read_jsonl(jsonl_path)
    texts, labels = [], []
    for r in rows:
        if label_key in r and r[label_key] is not None:
            texts.append(r[text_key])
            labels.append(int(r[label_key]))
    return Dataset.from_dict({"text": texts, "label": labels})


def _tokenize_fn(batch, tokenizer):
    # Tokenize a batch of sentences
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=config.MAX_SEQ_LEN
    )


def _compute_metrics(eval_pred):
    # Compute standard binary metrics
    logits = eval_pred.predictions
    preds = np.argmax(logits, axis=-1)
    labels = eval_pred.label_ids
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


def train_stage1(train_jsonl_path: Path, eval_jsonl_path: Path, output_model_dir: Path):
    # Train ClimateBERT classifier on weak labels
    set_global_seed(seed=getattr(config, "GLOBAL_SEED", 42))

    # Load training dataset (e.g., weak-only or weak+gold-corrected weak_label)
    ds_train = _load_text_label_dataset(train_jsonl_path)

    # Load evaluation dataset (recommended: weak-only backup to keep evaluation fixed)
    ds_eval = _load_text_label_dataset(eval_jsonl_path)

    tokenizer = AutoTokenizer.from_pretrained(config.CLIMATEBERT_ID)

    # Tokenize training set
    ds_train_tok = ds_train.map(lambda b: _tokenize_fn(b, tokenizer), batched=True)
    ds_train_tok = ds_train_tok.remove_columns(["text"]).with_format("torch")

    # Tokenize evaluation set
    ds_eval_tok = ds_eval.map(lambda b: _tokenize_fn(b, tokenizer), batched=True)
    ds_eval_tok = ds_eval_tok.remove_columns(["text"]).with_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(config.CLIMATEBERT_ID, num_labels=2)

    args = TrainingArguments(
        output_dir=str(config.STAGE1_MODEL_DIR),
        num_train_epochs=config.STAGE1_EPOCHS,
        per_device_train_batch_size=config.STAGE1_BATCH_TRAIN,
        per_device_eval_batch_size=config.STAGE1_BATCH_EVAL,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.STAGE1_LR,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        report_to=[],
        # Reproducibility-critical options
        seed=getattr(config, "GLOBAL_SEED", 42),  # Trainer internal RNG
        data_seed=getattr(config, "GLOBAL_SEED", 42),  # Dataset shuffling seed
        dataloader_num_workers=4  # avoid multi-worker nondeterminism
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train_tok,
        eval_dataset=ds_eval_tok,
        compute_metrics=_compute_metrics
    )

    trainer.train()
    trainer.save_model(str(output_model_dir))
    tokenizer.save_pretrained(str(output_model_dir))
    log_info(f"Stage1 model saved to: {output_model_dir}")

    # --- Evaluate & export figures/tables ---
    eval_pred = trainer.predict(ds_eval_tok)
    labels = eval_pred.label_ids
    logits = eval_pred.predictions  # shape: (N, 2)

    out_dir = Path(output_model_dir) / "eval_outputs"
    save_metrics_and_plots(labels=np.array(labels), logits=np.array(logits), out_dir=out_dir)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.stage1.train_causal_cls <train_jsonl_path> <eval_jsonl_path>")
        sys.exit(1)

    train_stage1(Path(sys.argv[1]), Path(sys.argv[2]), config.STAGE1_MODEL_DIR)
