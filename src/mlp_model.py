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



def fit_keras_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_units: Sequence[int] = (128, 64),
    dropout: float = 0.3,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
    use_batchnorm: bool = True,
    use_class_weight: bool = False,
    seed: int = 42,
    max_epochs: int = 45,
    batch_size: int = 256,
    patience: int = 6,
    verbose: int = 0,
) -> Tuple[keras.Model, Dict[str, list], float, int]:
    
    X_tr_f = np.asarray(X_tr, dtype=np.float32)
    y_tr_f = np.asarray(y_tr, dtype=np.float32)
    X_val_f = np.asarray(X_val, dtype=np.float32)
    y_val_f = np.asarray(y_val, dtype=np.float32)

    model = build_keras_mlp(
        input_dim=X_tr_f.shape[1],
        hidden_units=hidden_units,
        dropout=dropout,
        l2_reg=l2_reg,
        learning_rate=learning_rate,
        use_batchnorm=use_batchnorm,
        seed=seed,
    )

    class_weight = compute_balanced_class_weights(y_tr_f) if use_class_weight else None
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=int(patience),
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc",
            mode="max",
            factor=0.5,
            patience=max(2, int(patience) // 2),
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    t0 = time.perf_counter()
    hist = model.fit(
        X_tr_f,
        y_tr_f,
        validation_data=(X_val_f, y_val_f),
        epochs=int(max_epochs),
        batch_size=int(batch_size),
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=True,
        verbose=verbose,
    )
    fit_s = time.perf_counter() - t0

    history_dict = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best_epoch = int(np.argmax(history_dict["val_pr_auc"]) + 1)
    return model, history_dict, float(fit_s), best_epoch



def predict_keras_mlp(model: keras.Model, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
   
    X_f = np.asarray(X, dtype=np.float32)
    probs = model.predict(X_f, batch_size=int(batch_size), verbose=0).ravel()
    return np.clip(probs.astype(np.float64), 0.0, 1.0)
