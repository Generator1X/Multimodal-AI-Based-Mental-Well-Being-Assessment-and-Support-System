"""Train facial emotion recognition CNN on FER2013."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    FER_EMOTIONS,
    FER_MODEL_PATH,
    METADATA_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
    load_json,
    save_json,
)


def build_fer_cnn(input_shape: tuple = (48, 48, 1), n_classes: int = 7):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_fer_data() -> tuple:
    fer_dir = PROCESSED_DATA_DIR / "fer"
    if not (fer_dir / "X_train.npy").exists():
        raise FileNotFoundError("Run scripts/prepare_datasets.py first")
    X_train = np.load(fer_dir / "X_train.npy")
    y_train = np.load(fer_dir / "y_train.npy")
    X_val = np.load(fer_dir / "X_val.npy")
    y_val = np.load(fer_dir / "y_val.npy")
    X_test = np.load(fer_dir / "X_test.npy")
    y_test = np.load(fer_dir / "y_test.npy")
    return X_train, y_train, X_val, y_val, X_test, y_test


def train(epochs: int = 15, batch_size: int = 64) -> dict:
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    ensure_directories()
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    X_train, y_train, X_val, y_val, X_test, y_test = load_fer_data()
    model = build_fer_cnn(n_classes=len(FER_EMOTIONS))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    report = classification_report(y_test, y_pred, target_names=FER_EMOTIONS, output_dict=True)

    model.save(FER_MODEL_PATH)

    metadata = load_json(METADATA_PATH)
    metadata["fer"] = {
        "accuracy": acc,
        "macro_f1": f1,
        "epochs_trained": len(history.history["loss"]),
        "classification_report": report,
        "model_path": str(FER_MODEL_PATH),
    }
    save_json(metadata, METADATA_PATH)

    print(f"FER model saved. Test accuracy: {acc:.4f}, Macro F1: {f1:.4f}")
    return metadata["fer"]


if __name__ == "__main__":
    train()
