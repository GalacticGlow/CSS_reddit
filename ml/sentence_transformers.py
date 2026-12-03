from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("model_training_data_final.csv")
EMBEDDINGS_PATH = Path("mpnet_embeddings.npy")
OUTPUT_DIR = Path("stance_models")

TEXT_COLUMNS = ["post_title", "comment_text"]

TARGET_COLUMNS = [
    "ukraine_stance",
    "russia_stance",
    "western_support_stance",
    "war_position",
]

EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

TEST_SIZE = 0.20
RANDOM_STATE = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

required_columns = TEXT_COLUMNS + TARGET_COLUMNS
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Keep this text construction consistent with your previous
# MPNet experiment.
titles = df["post_title"].fillna("").astype(str)
comments = df["comment_text"].fillna("").astype(str)

texts = (
    titles + "\n" + comments
).tolist()

print(f"Loaded {len(df):,} comments")


# ============================================================
# 2. GENERATE OR LOAD EMBEDDINGS
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Embedding device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

if EMBEDDINGS_PATH.exists():
    print(f"Loading embeddings from {EMBEDDINGS_PATH}")

    embeddings = np.load(EMBEDDINGS_PATH)

    if len(embeddings) != len(df):
        raise ValueError(
            "Embedding count does not match CSV row count. "
            "Regenerate embeddings for this exact CSV."
        )

else:
    print("Generating MPNet embeddings...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=device,
    )

    embeddings = embedding_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    np.save(EMBEDDINGS_PATH, embeddings)

    print(f"Saved embeddings: {EMBEDDINGS_PATH}")

print("Embedding shape:", embeddings.shape)


# ============================================================
# 3. INSPECT LABEL DISTRIBUTIONS
# ============================================================

print("\n" + "=" * 65)
print("LABEL DISTRIBUTIONS")
print("=" * 65)

for target in TARGET_COLUMNS:
    labels = df[target].astype("string").str.strip()
    labels = labels.replace("", pd.NA).dropna()

    print(f"\n{target}")
    print(labels.value_counts().to_string())


# ============================================================
# 4. TRAIN AND EVALUATE EACH CLASSIFIER
# ============================================================

reports = {}

for target in TARGET_COLUMNS:

    print("\n" + "=" * 65)
    print(f"TRAINING CLASSIFIER: {target}")
    print("=" * 65)

    # Select rows with an actual label for this target.
    labels = df[target].astype("string").str.strip()
    valid_mask = labels.notna() & labels.ne("")

    row_indices = np.flatnonzero(valid_mask.to_numpy())
    y = labels[valid_mask].astype(str).to_numpy()
    X = embeddings[row_indices]

    # Each stance has its own label distribution.
    class_counts = pd.Series(y).value_counts()

    print(f"Labeled rows: {len(y):,}")
    print("Classes:")
    print(class_counts.to_string())

    if len(class_counts) < 2:
        print("SKIPPED: Need at least two target classes.")
        continue

    # Stratification requires at least two examples per class.
    if class_counts.min() < 2:
        print(
            "SKIPPED: At least one class has fewer than "
            "two examples. More labeled examples are needed."
        )
        continue

    # This is a held-out evaluation split.
    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Lightweight classifier; no transformer fine-tuning.
    model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print(f"\nAccuracy:   {accuracy:.4f}")
    print(f"Macro F1:   {macro_f1:.4f}")
    print(f"Weighted F1:{weighted_f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        labels=model.classes_,
        output_dict=True,
        zero_division=0,
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=model.classes_,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=model.classes_,
        )
    )

    # Save held-out evaluation results.
    reports[target] = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "class_counts": {
            str(k): int(v)
            for k, v in class_counts.items()
        },
        "classification_report": report,
    }

    # --------------------------------------------------------
    # REFIT ON ALL AVAILABLE LABELED DATA
    # --------------------------------------------------------
    # The evaluation above uses a held-out test set.
    # For future inference, refit using all labeled examples.

    final_model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )

    final_model.fit(X, y)

    model_path = OUTPUT_DIR / f"{target}_logreg.joblib"
    joblib.dump(final_model, model_path)

    print(f"Saved final classifier: {model_path}")


# ============================================================
# 5. SAVE ALL EVALUATION REPORTS
# ============================================================

report_path = OUTPUT_DIR / "evaluation_reports.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(reports, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 65)
print("TRAINING COMPLETE")
print("=" * 65)

print(f"Saved models and reports in: {OUTPUT_DIR.resolve()}")
print(f"Evaluation report: {report_path}")