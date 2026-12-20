from __future__ import annotations

import os
import time
from typing import Dict, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

_DETERMINISM_ENABLED = False



def enable_deterministic_tf() -> None:
   
    global _DETERMINISM_ENABLED
    if not _DETERMINISM_ENABLED:
        tf.config.experimental.enable_op_determinism()
        _DETERMINISM_ENABLED = True

def compute_balanced_class_weights(y: np.ndarray) -> Dict[int, float]:
    y_int = np.asarray(y, dtype=int)
    n = len(y_int)
    n_pos = int((y_int == 1).sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both classes not present")
    return {0: float(n / (2.0 * n_neg)), 1: float(n / (2.0 * n_pos))}

