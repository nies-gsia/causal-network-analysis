# Minimal logging utilities without external dependencies.

import datetime

def log_info(msg: str):
    # Print an info message with timestamp
    now = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"[INFO {now}] {msg}")

def log_warn(msg: str):
    # Print a warning message with timestamp
    now = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"[WARN {now}] {msg}")

def log_error(msg: str):
    # Print an error message with timestamp
    now = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"[ERROR {now}] {msg}")
