from __future__ import annotations

import os
import time
from typing import Dict, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

_DETERMINISM_ENABLED = False