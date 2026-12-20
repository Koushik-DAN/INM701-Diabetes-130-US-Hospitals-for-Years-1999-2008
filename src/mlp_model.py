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



def build_keras_mlp(
    input_dim: int,
    hidden_units: Sequence[int] = (128, 64),
    dropout: float = 0.3,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
    use_batchnorm: bool = True,
    seed: int = 42,
) -> keras.Model:
    enable_deterministic_tf()
    keras.backend.clear_session()
    keras.utils.set_random_seed(int(seed))

    reg = keras.regularizers.l2(float(l2_reg)) if l2_reg and l2_reg > 0 else None

    inputs = keras.layers.Input(shape=(int(input_dim),), name="clinical_features")
    x = inputs
    for idx, units in enumerate(hidden_units, start=1):
        x = keras.layers.Dense(
            int(units),
            use_bias=not use_batchnorm,
            kernel_initializer="he_normal",
            kernel_regularizer=reg,
            name=f"dense_{idx}",
        )(x)
        if use_batchnorm:
            x = keras.layers.BatchNormalization(name=f"bn_{idx}")(x)
        x = keras.layers.Activation("relu", name=f"relu_{idx}")(x)
        if dropout and dropout > 0:
            x = keras.layers.Dropout(float(dropout), name=f"dropout_{idx}")(x)

    outputs = keras.layers.Dense(1, activation="sigmoid", name="readmit_prob")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="clinical_mlp")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(curve="PR", name="pr_auc"),
            keras.metrics.AUC(curve="ROC", name="roc_auc"),
        ],
    )
    return model
