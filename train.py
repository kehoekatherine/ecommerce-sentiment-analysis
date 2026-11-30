"""Train a versioned retail sentiment model outside the public app."""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.model_selection import train_test_split


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def read_rows(raw):
    labels = {}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    fields = set(reader.fieldnames or ())
    if "text" not in fields or not {"label", "stars"} & fields:
        raise ValueError("CSV requires text and either label or stars.")
    for row in reader:
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip().lower()
        if not label:
            try:
                stars = int(row.get("stars") or "")
            except ValueError:
                raise ValueError("An empty label needs an integer star rating.") from None
            if stars not in range(1, 6):
                raise ValueError("Stars must be in the range 1–5.")
            if stars == 3:
                continue
            label = "positive" if stars > 3 else "negative"
        if label not in {"positive", "negative"} or not tokens(text):
            raise ValueError("Expected usable English text and a positive or negative label.")
        key = " ".join(tokens(text))
        value = int(label == "positive")
        if key in labels and labels[key] != value:
            raise ValueError("Conflicting labels for the same normalised review.")
        labels[key] = value
    return list(labels), list(labels.values())


def evaluate(y, proba, text, vectorizer):
    predictions = proba >= 0.5
    known = np.asarray(vectorizer.transform(text).getnnz(axis=1)) > 0
    accepted = known & (np.maximum(proba, 1 - proba) >= 0.7)
    return {
        "rows": len(y),
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(y, predictions, average="macro"),
        "negative_recall": recall_score(y, predictions, pos_label=0),
        "log_loss": log_loss(y, proba, labels=[0, 1]),
        "coverage_at_0_7": float(accepted.mean()),
        "accepted_accuracy": accuracy_score(np.asarray(y)[accepted], predictions[accepted])
        if accepted.any() else None,
    }


def train(csv_path, output, mode, version):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", version):
        raise ValueError("Use a version containing letters, numbers, dots, underscores or hyphens.")
    if mode not in {"quick", "standard", "full"}:
        raise ValueError("Use quick, standard or full mode.")
    raw = Path(csv_path).read_bytes()
    texts, labels = read_rows(raw)
    if min(labels.count(0), labels.count(1)) < 10:
        raise ValueError("Supply at least 10 unique reviews per class.")
    if mode == "quick" and len(texts) > 2000:
        texts, _, labels, _ = train_test_split(
            texts, labels, train_size=2000, stratify=labels, random_state=42
        )
    fit, holdout, y_fit, y_holdout = train_test_split(
        texts, labels, test_size=0.4, stratify=labels, random_state=42
    )
    val, test, y_val, y_test = train_test_split(
        holdout, y_holdout, test_size=0.5, stratify=y_holdout, random_state=42
    )
    vectorizer = CountVectorizer(tokenizer=tokens, token_pattern=None, binary=True)
    x_fit = vectorizer.fit_transform(fit)
    x_val = vectorizer.transform(val)
    candidates = [1.0] if mode == "quick" else [0.1, 1.0, 3.0]
    models = [
        LogisticRegression(C=c, class_weight="balanced", random_state=42).fit(x_fit, y_fit)
        for c in candidates
    ]
    model = min(models, key=lambda m: log_loss(y_val, m.predict_proba(x_val), labels=[0, 1]))
    out = Path(output) / version
    out.mkdir(parents=True, exist_ok=False)
    artifact = {
        "version": version,
        "format": "binary-bow-logistic-v1",
        "intercept": float(model.intercept_[0]),
        "weights": dict(zip(vectorizer.get_feature_names_out(), model.coef_[0].tolist())),
    }
    try:
        metrics = {
            "mode": mode,
            "data_sha256": hashlib.sha256(raw).hexdigest(),
            "selected_c": model.C,
            "test": evaluate(y_test, model.predict_proba(vectorizer.transform(test))[:, 1], test, vectorizer),
        }
        if mode == "full":
            metrics["keras_test"] = train_keras(fit, val, test, y_fit, y_val, y_test, out)
        (out / "model.json").write_text(json.dumps(artifact, sort_keys=True))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    except Exception:
        shutil.rmtree(out)
        raise
    return out


def train_keras(fit, val, test, y_fit, y_val, y_test, out):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    vectorizer = tf.keras.layers.TextVectorization(max_tokens=20000, output_sequence_length=128)
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(fit).batch(128))
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(), dtype=tf.string),
        vectorizer,
        tf.keras.layers.Embedding(len(vectorizer.get_vocabulary()), 64, mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    fit_data = tf.data.Dataset.from_tensor_slices((fit, y_fit)).cache()
    fit_data = fit_data.shuffle(len(fit), seed=42).batch(128).prefetch(tf.data.AUTOTUNE)
    val_data = tf.data.Dataset.from_tensor_slices((val, y_val)).batch(128).cache().prefetch(tf.data.AUTOTUNE)
    checkpoint = out / "best.keras"
    model.fit(fit_data, validation_data=val_data, epochs=15, callbacks=[
        tf.keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=True),
        tf.keras.callbacks.EarlyStopping(patience=2),
    ])
    best = tf.keras.models.load_model(checkpoint)
    proba = best.predict(tf.data.Dataset.from_tensor_slices(test).batch(128), verbose=0).ravel()
    return {"device": device, "rows": len(test), "log_loss": log_loss(y_test, proba),
            "accuracy": accuracy_score(y_test, proba >= 0.5),
            "macro_f1": f1_score(y_test, proba >= 0.5, average="macro"),
            "negative_recall": recall_score(y_test, proba >= 0.5, pos_label=0)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--mode", choices=["quick", "standard", "full"], default="standard")
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", default="runs")
    args = parser.parse_args()
    print(train(args.csv, args.output, args.mode, args.version))
