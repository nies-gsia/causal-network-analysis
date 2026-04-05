# I/O helpers for JSONL and directories.

import json
from pathlib import Path

def ensure_parent_dir(path: Path):
    # Ensure the parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

def read_jsonl(path: Path):
    # Read JSONL into a list of dicts
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def write_jsonl(items, path: Path):
    # Write list of dicts to JSONL
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def append_jsonl(items, path: Path):
    # Append list of dicts to a JSONL file (one JSON object per line)
    ensure_parent_dir(path)
    with path.open("a", encoding="utf-8") as f:
        for obj in items:
            # json.dumps converts the Python dict to a JSON string
            # ensure_ascii=False keeps non-ASCII characters (e.g., Japanese) as-is
            line = json.dumps(obj, ensure_ascii=False)
            # Each JSONL record must end with a newline
            f.write(line + "\n")

