import os
import random
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = "/Volumes/css/gold/llm_labeled/model_training_data.csv"
MODEL_NAME = "FacebookAI/roberta-base"
OUTPUT_DIR = "/Volumes/css/gold/llm_labeled/ukraine_applicability_finetuned"
MAX_LENGTH = 512
SEED = 42

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# 3. LOAD AND PREPARE DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "post_title",
    "comment_text",
    "ukraine_stance",
]

missing_columns = set(required_columns) - set(df.columns)
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df.dropna(subset=["ukraine_stance"]).copy()

# Binary target:
# 0 = not applicable
# 1 = applicable
df["labels"] = (
    df["ukraine_stance"] != "not_applicable"
).astype(int)

# Use title + comment as model input
df["text"] = (
    df["post_title"].fillna("").astype(str)
    + "\n"
    + df["comment_text"].fillna("").astype(str)
).str.strip()

df = df[df["text"].str.len() > 0].copy()
df = df.reset_index(drop=True)

print("\nTotal labeled comments:", len(df))
print("\nClass distribution:")
print(
    df["labels"]
    .map({0: "not_applicable", 1: "applicable"})
    .value_counts()
)

# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    stratify=df["labels"],
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nTraining rows:", len(train_df))
print("Test rows:", len(test_df))

# ============================================================
# 5. TOKENIZATION
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_ds = Dataset.from_pandas(
    train_df[["text", "labels"]],
    preserve_index=False,
)

test_ds = Dataset.from_pandas(
    test_df[["text", "labels"]],
    preserve_index=False,
)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_ds = train_ds.map(
    tokenize,
    batched=True,
    remove_columns=["text"],
)

test_ds = test_ds.map(
    tokenize,
    batched=True,
    remove_columns=["text"],
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# ============================================================
# 6. LOAD PRETRAINED CLASSIFICATION MODEL
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "not_applicable",
        1: "applicable",
    },
    label2id={
        "not_applicable": 0,
        "applicable": 1,
    },
)

# ============================================================
# 7. EVALUATION METRICS
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_applicable": f1_score(
            labels, predictions, zero_division=0
        ),
        "precision_applicable": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall_applicable": recall_score(
            labels, predictions, zero_division=0
        ),
    }

# ============================================================
# 8. TRAINING CONFIGURATION
# ============================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,

    num_train_epochs=3,
    weight_decay=0.01,
    warmup_steps=50,

    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_applicable",
    greater_is_better=True,
    save_total_limit=2,

    logging_steps=25,
    report_to="none",
    seed=SEED,

    fp16=torch.cuda.is_available(),
    use_cpu=not torch.cuda.is_available(),
)

# ============================================================
# 9. TRAIN
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=1
        )
    ],
)

trainer.train()

# ============================================================
# 10. EVALUATE
# ============================================================

pred_output = trainer.predict(test_ds)

y_true = pred_output.label_ids
y_pred = np.argmax(
    pred_output.predictions,
    axis=1,
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Applicable F1:", f1_score(y_true, y_pred))
print("Applicable precision:", precision_score(y_true, y_pred))
print("Applicable recall:", recall_score(y_true, y_pred))

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "not_applicable",
            "applicable",
        ],
        zero_division=0,
    )
)

print("\nConfusion matrix:")
print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )
)

# ============================================================
# 11. SAVE MODEL AND TOKENIZER
# ============================================================

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\nModel saved to:", os.path.abspath(OUTPUT_DIR))
