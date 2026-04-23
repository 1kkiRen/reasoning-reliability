from __future__ import annotations

import os
import random
from typing import Final, Optional

import numpy as np
import torch


DEFAULT_SEED: Final[int] = 42
_CUBLAS_WORKSPACE_CONFIG: Final[str] = ":4096:8"


def resolve_seed(*candidates: Optional[object], default: int = DEFAULT_SEED) -> int:
    for candidate in candidates:
        if candidate is not None:
            return int(candidate)
    return int(default)


def configure_reproducibility(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", _CUBLAS_WORKSPACE_CONFIG)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False

    torch.use_deterministic_algorithms(True)
