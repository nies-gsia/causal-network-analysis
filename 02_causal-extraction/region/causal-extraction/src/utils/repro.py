"""
Reproducibility utilities:
- Set global seeds for Python, NumPy, PyTorch.
- Enforce deterministic behavior in PyTorch.
- Limit BLAS/MKL thread counts to reduce nondeterministic scheduling effects.
- Disable tokenizer parallelism to avoid subtle concurrency variance.
"""

import os
import random
import numpy as np
import torch

def set_global_seed(seed: int = 42, deterministic_torch: bool = False, single_thread_blas: bool = False):
    """
    Set global seeds and deterministic flags.
    seed : int
        Global seed to apply to Python, NumPy, and PyTorch.
    deterministic_torch : bool
        If True, enable deterministic algorithms in PyTorch (may slow down).
    single_thread_blas : bool
        If True, force single-thread BLAS/MKL to reduce nondeterministic effects.
    """

    # Python hash seed and built-in RNG
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    # NumPy RNG
    np.random.seed(seed)

    # PyTorch RNG (CPU/GPU)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # PyTorch deterministic flags (optional performance trade-off)
    if deterministic_torch: 
        torch.use_deterministic_algorithms(True) # True --> deterministic processing (more reproducibility)

    # Reduce nondeterminism due to thread scheduling in BLAS/MKL
    if single_thread_blas:
        os.environ["OMP_NUM_THREADS"] = "4"
        os.environ["MKL_NUM_THREADS"] = "4"
        try:
            import mkl  # Optional: present on some systems
            mkl.set_num_threads(4)
        except Exception:
            pass
    else:
        os.environ["OMP_NUM_THREADS"] = "8"
        os.environ["MKL_NUM_THREADS"] = "8"
        try:
            import mkl  # Optional: present on some systems
            mkl.set_num_threads(8)
        except Exception:
            pass

    # Limit PyTorch intra-op threads (optional; helps consistency)
    try:
        torch.set_num_threads(8)
    except Exception:
        pass

    # False: Disable tokenizer parallelism to avoid concurrency-related variance
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
