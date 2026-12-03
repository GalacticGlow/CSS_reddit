import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

INPUT_CSV = Path(r"C:\PyCharm Python BS\reddit-parser\comments_enriched.csv")

PROJECT_DIR = Path(r"C:\PyCharm Python BS\reddit-parser")
STANCE_DIR = PROJECT_DIR / "stance_models"

# Point this to the directory containing the saved RoBERTa
# model files, including config.json and model weights.
ROBERTA_DIR = PROJECT_DIR / "roberta"

OUTPUT_DIR = PROJECT_DIR / "inference_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Start with 10,000 rows. Later change to None for the full CSV.
MAX_ROWS = None

# Number of input rows held in memory per chunk.
CHUNK_SIZE = 2000

# Batch sizes for neural model inference.
ROBERTA_BATCH_SIZE = 16
MPNET_BATCH_SIZE = 32
MAX_LENGTH = 512

EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

TARGETS = [
    "ukraine_stance",
    "russia_stance",
    "western_support_stance",
    "war_position",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():
    print(f"Using device: {DEVICE}")

    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA is unavailable; inference will use CPU.")

    print("\nLoading RoBERTa applicability model...")

    tokenizer = AutoTokenizer.from_pretrained(str(ROBERTA_DIR))
    roberta = AutoModelForSequenceClassification.from_pretrained(
        str(ROBERTA_DIR)
    )
    roberta.to(DEVICE)
    roberta.eval()

    print("Loading MPNet embedding model...")

    embedder = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=DEVICE,
    )

    print("Loading stance classifiers...")

    stance_models = {}

    for target in TARGETS:
        model_path = STANCE_DIR / f"{target}_logreg.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing stance model: {model_path}"
            )

        stance_models[target] = joblib.load(model_path)

    return tokenizer, roberta, embedder, stance_models


# ============================================================
# ROBERTA: IS THIS COMMENT APPLICABLE?
# ============================================================

def predict_applicability(texts, tokenizer, model):
    probabilities = []

    for start in range(0, len(texts), ROBERTA_BATCH_SIZE):
        batch = texts[start:start + ROBERTA_BATCH_SIZE]

        tokens = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        tokens = {
            key: value.to(DEVICE)
            for key, value in tokens.items()
        }

        with torch.inference_mode():
            logits = model(**tokens).logits
            probs = torch.softmax(logits, dim=1)

        # IMPORTANT:
        # This assumes class ID 1 means "applicable",
        # as in the original training code.
        probabilities.extend(
            probs[:, 1].cpu().numpy().tolist()
        )

    probabilities = np.asarray(probabilities)

    # Same default decision threshold as ordinary binary
    # classification: applicable if probability >= 0.5.
    predictions = (probabilities >= 0.5).astype(int)

    return predictions, probabilities


# ============================================================
# MPNET + LOGISTIC REGRESSION: PREDICT STANCES
# ============================================================

def predict_stances(texts, applicable_mask, embedder, stance_models):
    results = {}

    # Default predictions for comments deemed not applicable.
    for target in TARGETS:
        results[f"{target}_pred"] = np.full(
            len(texts), "not_applicable", dtype=object
        )
        results[f"{target}_confidence"] = np.full(
            len(texts), np.nan, dtype=float
        )

    applicable_indices = np.flatnonzero(applicable_mask)

    if len(applicable_indices) == 0:
        return results

    applicable_texts = [
        texts[i] for i in applicable_indices
    ]

    # Embeddings must use the same model and text construction
    # as during training.
    embeddings = embedder.encode(
        applicable_texts,
        batch_size=MPNET_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    for target, model in stance_models.items():
        predictions = model.predict(embeddings)

        # Logistic Regression supplies class probabilities.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(embeddings)
            confidence = probabilities.max(axis=1)
        else:
            confidence = np.full(len(predictions), np.nan)

        pred_column = results[f"{target}_pred"]
        conf_column = results[f"{target}_confidence"]

        pred_column[applicable_indices] = predictions
        conf_column[applicable_indices] = confidence

    return results


# ============================================================
# PROCESS ONE CHUNK
# ============================================================

def process_chunk(
    df,
    tokenizer,
    roberta,
    embedder,
    stance_models,
):
    required_columns = {"post_title", "comment_text"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {sorted(missing)}"
        )

    titles = df["post_title"].fillna("").astype(str)
    comments = df["comment_text"].fillna("").astype(str)

    texts = (titles + "\n" + comments).tolist()

    applicable_pred, applicable_prob = predict_applicability(
        texts, tokenizer, roberta
    )

    df["applicable_pred"] = applicable_pred
    df["applicable_probability"] = applicable_prob

    stance_results = predict_stances(
        texts=texts,
        applicable_mask=(applicable_pred == 1),
        embedder=embedder,
        stance_models=stance_models,
    )

    for column, values in stance_results.items():
        df[column] = values

    return df


# ============================================================
# MAIN: RESTARTABLE CHUNK PROCESSING
# ============================================================

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV}"
        )

    tokenizer, roberta, embedder, stance_models = load_models()

    print(f"\nInput: {INPUT_CSV}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Chunk size: {CHUNK_SIZE:,}")
    print(f"Row limit: {MAX_ROWS}")
    print("\nStarting inference...\n")

    started_at = time.time()
    processed_this_run = 0
    skipped_chunks = 0

    reader = pd.read_csv(
        INPUT_CSV,
        chunksize=CHUNK_SIZE,
        nrows=MAX_ROWS,
        # Keep IDs and numeric-looking text intact.
        dtype={"comment_id": "string"},
        low_memory=False,
    )

    for chunk_index, chunk in enumerate(reader):
        output_path = OUTPUT_DIR / f"chunk_{chunk_index:06d}.csv"
        temp_path = OUTPUT_DIR / f"chunk_{chunk_index:06d}.tmp"

        # If the completed output exists, do not repeat inference.
        if output_path.exists():
            skipped_chunks += 1
            continue

        chunk_started = time.time()

        result = process_chunk(
            chunk,
            tokenizer,
            roberta,
            embedder,
            stance_models,
        )

        # Write to a temporary file first, then rename it.
        # This prevents an interrupted write from looking complete.
        result.to_csv(temp_path, index=False)
        temp_path.replace(output_path)

        elapsed = time.time() - chunk_started
        processed_this_run += len(result)

        applicable_count = int(
            result["applicable_pred"].sum()
        )

        print(
            f"Chunk {chunk_index}: "
            f"{len(result):,} rows in {elapsed:.1f}s | "
            f"{len(result) / max(elapsed, 0.001):.1f} rows/sec | "
            f"applicable: {applicable_count:,} | "
            f"saved: {output_path.name}"
        )

        # Save a small run-status file after every successful chunk.
        status = {
            "input_csv": str(INPUT_CSV),
            "max_rows": MAX_ROWS,
            "chunk_size": CHUNK_SIZE,
            "processed_this_run": processed_this_run,
            "skipped_chunks": skipped_chunks,
            "last_completed_chunk": chunk_index,
            "elapsed_seconds": round(
                time.time() - started_at, 2
            ),
        }

        (OUTPUT_DIR / "run_status.json").write_text(
            json.dumps(status, indent=2),
            encoding="utf-8",
        )

    total_elapsed = time.time() - started_at

    print("\n" + "=" * 55)
    print("INFERENCE RUN FINISHED")
    print("=" * 55)
    print(f"Rows processed this run: {processed_this_run:,}")
    print(f"Chunks skipped: {skipped_chunks:,}")
    print(f"Elapsed: {total_elapsed / 60:.2f} minutes")

    if processed_this_run:
        print(
            "Average throughput this run: "
            f"{processed_this_run / max(total_elapsed, 0.001):.1f} rows/sec"
        )

    print(f"Results are in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()