# ================================================================
# KANNADA OFFENSIVE / HATE SPEECH DETECTION
# COMPLETE RESEARCH EXPERIMENT
#
# Binary classification:
#   0 = Neutral
#   1 = Hate Speech (Offensive + Hate Speech)
#
# EXPERIMENTS:
#   A. Frozen Wav2Vec2 embeddings:
#       - SVM
#       - Random Forest
#       - MLP
#
#   B. Fine-tuned Transformers:
#       - Wav2Vec2
#       - XLS-R
#       - HuBERT
#       - WavLM
#
# OUTPUTS:
#   - Metrics
#   - Classification reports
#   - Confusion matrices
#   - Training logs
#   - Model checkpoints
#   - Predictions
#   - Experiment configurations
#   - Runtime information
#   - Comparative results
# ================================================================

import os
import json
import time
import random
import hashlib
import platform
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import librosa
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

from torch import nn
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")


# ================================================================
# 1. CONFIGURATION
# ================================================================

CSV_PATH = os.environ.get("KAHS_CSV", "data/segments/labels.csv")

AUDIO_DIR = os.environ.get("KAHS_AUDIO_DIR", "data/segments")

OUT_DIR = os.environ.get("KAHS_OUT_DIR", "results/classical_run")

TARGET_SR = 16000
MAX_DURATION = 10
MAX_SAMPLES = TARGET_SR * MAX_DURATION

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.10

SEED = 42

BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 4

EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

NUM_WORKERS = 0

# Run individual experiment groups
RUN_FROZEN_BASELINE = True
RUN_FINE_TUNING = True

# Start with True to run all four transformers.
# This requires substantial GPU memory and time.
TRANSFORMER_MODELS = {
    "wav2vec2_base": "facebook/wav2vec2-base",

    "xlsr_300m": "facebook/wav2vec2-xls-r-300m",

    "hubert_base": "facebook/hubert-base-ls960",

    "wavlm_base_plus": "microsoft/wavlm-base-plus",
}

# Frozen embedding model
EMBEDDING_MODEL = "facebook/wav2vec2-base"

# Labels are explicitly defined.
LABEL_MAP = {
    "neutral": 0,
    "offensive": 1,
    "hate speech": 1,
    "hate_speech": 1,
    "hate": 1,
}

CLASS_NAMES = ["Neutral", "Hate Speech"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================
# 2. REPRODUCIBILITY
# ================================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

os.makedirs(OUT_DIR, exist_ok=True)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False, default=str)


# ================================================================
# 3. EXPERIMENT METADATA
# ================================================================

experiment_info = {

    "experiment_name": "Kannada Binary Hate Speech Detection",

    "experiment_id": datetime.now().strftime("%Y%m%d_%H%M%S"),

    "task": "Binary Audio Classification",

    "classes": {
        "0": "Neutral",
        "1": "Hate Speech (Offensive + Hate Speech)",
    },

    "sample_rate": TARGET_SR,

    "maximum_audio_duration": MAX_DURATION,

    "seed": SEED,

    "test_size": TEST_SIZE,

    "validation_size": VALIDATION_SIZE,

    "batch_size": BATCH_SIZE,

    "epochs": EPOCHS,

    "learning_rate": LEARNING_RATE,

    "device": DEVICE,

    "gpu": (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "CPU"
    ),

    "python_version": platform.python_version(),

    "pytorch_version": torch.__version__,

}

save_json(
    experiment_info,
    os.path.join(OUT_DIR, "experiment_metadata.json")
)


# ================================================================
# 4. LOAD AND TRANSFORM DATASET
# ================================================================

print("\n" + "=" * 70)
print("LOADING DATASET")
print("=" * 70)

df = pd.read_csv(CSV_PATH)

required_columns = {"file", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV must contain columns: {required_columns}"
    )

df["path"] = df["file"].apply(
    lambda x: os.path.join(AUDIO_DIR, str(x))
)

df = df[df["path"].apply(os.path.isfile)].copy()

df["original_label"] = df["label"].astype(str)

df["normalized_label"] = (
    df["original_label"]
    .str.strip()
    .str.lower()
    .str.replace("_", " ", regex=False)
    .str.replace("-", " ", regex=False)
    .str.replace(r"\s+", " ", regex=True)
)

# Map labels internally. Original CSV remains unchanged.

df["binary_label"] = df["normalized_label"].map(
    {
        "neutral": 0,
        "offensive": 1,
        "hate speech": 1,
        "hate": 1,
    }
)

unknown = df[df["binary_label"].isna()]

if len(unknown) > 0:

    print("\nUnknown labels found:")

    print(unknown["original_label"].value_counts())

    raise ValueError(
        "Update LABEL_MAP to handle all original label names."
    )

df["binary_label"] = df["binary_label"].astype(int)

df = df.reset_index(drop=True)

print("\nOriginal distribution:")

print(df["original_label"].value_counts())

print("\nBinary distribution:")

print(
    df["binary_label"]
    .map({0: "Neutral", 1: "Hate Speech"})
    .value_counts()
)

print("\nTotal samples:", len(df))


# ================================================================
# 5. AUDIO VALIDATION
# ================================================================

print("\nValidating audio files...")

valid_indices = []
audio_errors = []

for idx, row in tqdm(df.iterrows(), total=len(df)):

    try:

        audio, _ = librosa.load(
            row["path"],
            sr=TARGET_SR,
            mono=True
        )

        if len(audio) == 0:
            raise ValueError("Empty audio")

        valid_indices.append(idx)

    except Exception as exc:

        audio_errors.append({
            "file": row["file"],
            "error": str(exc)
        })


df = df.iloc[valid_indices].reset_index(drop=True)

save_json(
    audio_errors,
    os.path.join(OUT_DIR, "audio_validation_errors.json")
)

print("Valid audio samples:", len(df))

if len(df) == 0:
    raise RuntimeError("No valid audio files found.")


# ================================================================
# 6. TRAIN / VALIDATION / TEST SPLIT
# ================================================================

# IMPORTANT:
# All experiments use the same split.
#
# If several segments come from the same original recording,
# use a group-based split instead of this random split.
# Random splitting related segments can cause data leakage.

indices = np.arange(len(df))

train_val_idx, test_idx = train_test_split(
    indices,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=df["binary_label"]
)

train_idx, val_idx = train_test_split(
    train_val_idx,
    test_size=VALIDATION_SIZE,
    random_state=SEED,
    stratify=df.iloc[train_val_idx]["binary_label"]
)

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

print("\nDataset split:")

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

for name, subset in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    print(f"\n{name} distribution:")

    print(subset["binary_label"].value_counts())

# Save exact split for reproducibility.

split_data = {

    "train": train_df["file"].tolist(),

    "validation": val_df["file"].tolist(),

    "test": test_df["file"].tolist(),

}

save_json(
    split_data,
    os.path.join(OUT_DIR, "dataset_split.json")
)

train_df.to_csv(
    os.path.join(OUT_DIR, "train_manifest.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(OUT_DIR, "validation_manifest.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(OUT_DIR, "test_manifest.csv"),
    index=False
)


# ================================================================
# 7. COMMON EVALUATION FUNCTION
# ================================================================

all_results = []


def evaluate_model(
    model_name,
    y_true,
    y_pred,
    output_dir,
    training_time=None,
    inference_time=None
):

    os.makedirs(output_dir, exist_ok=True)

    metrics = {

        "model": model_name,

        "accuracy": accuracy_score(y_true, y_pred),

        "macro_precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "neutral_f1": f1_score(
            y_true, y_pred,
            labels=[0],
            average=None,
            zero_division=0
        )[0],

        "hate_speech_f1": f1_score(
            y_true, y_pred,
            labels=[1],
            average=None,
            zero_division=0
        )[0],

        "training_time_seconds": training_time,

        "inference_time_seconds": inference_time,

    }

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    save_json(
        metrics,
        os.path.join(output_dir, "metrics.json")
    )

    save_json(
        report,
        os.path.join(output_dir, "classification_report.json")
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        os.path.join(output_dir, "confusion_matrix.csv")
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"{model_name} - Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "confusion_matrix.png"),
        dpi=300
    )

    plt.close()

    all_results.append(metrics)

    print("\nMetrics:")

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")


# ================================================================
# 8. AUDIO LOADING FUNCTION
# ================================================================

def load_audio(path):

    speech, _ = librosa.load(
        path,
        sr=TARGET_SR,
        mono=True
    )

    if len(speech) > MAX_SAMPLES:
        speech = speech[:MAX_SAMPLES]

    return speech.astype(np.float32)


# ================================================================
# EXPERIMENT A
# FROZEN WAV2VEC2 EMBEDDINGS
# ================================================================

if RUN_FROZEN_BASELINE:

    print("\n" + "=" * 70)
    print("EXPERIMENT A: FROZEN WAV2VEC2 EMBEDDINGS")
    print("=" * 70)

    baseline_dir = os.path.join(
        OUT_DIR,
        "01_frozen_embeddings"
    )

    os.makedirs(baseline_dir, exist_ok=True)

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        EMBEDDING_MODEL
    )

    encoder = AutoModel.from_pretrained(
        EMBEDDING_MODEL
    )

    encoder.to(DEVICE)
    encoder.eval()

    def extract_embeddings(dataframe):

        features = []

        for _, row in tqdm(
            dataframe.iterrows(),
            total=len(dataframe)
        ):

            speech = load_audio(row["path"])

            inputs = feature_extractor(
                speech,
                sampling_rate=TARGET_SR,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(DEVICE)
                for key, value in inputs.items()
            }

            with torch.no_grad():

                outputs = encoder(**inputs)

                embedding = (
                    outputs.last_hidden_state
                    .mean(dim=1)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )

            features.append(embedding)

        return np.asarray(
            features,
            dtype=np.float32
        )

    X_train = extract_embeddings(train_df)
    X_val = extract_embeddings(val_df)
    X_test = extract_embeddings(test_df)

    y_train = train_df["binary_label"].to_numpy()
    y_val = val_df["binary_label"].to_numpy()
    y_test = test_df["binary_label"].to_numpy()

    np.savez_compressed(
        os.path.join(baseline_dir, "embeddings.npz"),
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test
    )

    print("\nEmbedding shape:", X_train.shape)

    del encoder
    torch.cuda.empty_cache()

    # ------------------------------------------------------------
    # CLASSIFIERS
    # ------------------------------------------------------------

    classifiers = {

        "SVM_RBF": Pipeline([

            ("scaler", StandardScaler()),

            ("classifier", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=SEED
            ))

        ]),

        "Random_Forest": Pipeline([

            ("scaler", StandardScaler()),

            ("classifier", RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1
            ))

        ]),

        "MLP": Pipeline([

            ("scaler", StandardScaler()),

            ("classifier", MLPClassifier(
                hidden_layer_sizes=(512, 256),
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=SEED
            ))

        ])

    }

    for name, pipeline in classifiers.items():

        print("\nTraining:", name)

        model_dir = os.path.join(
            baseline_dir,
            name
        )

        os.makedirs(model_dir, exist_ok=True)

        start = time.time()

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        if name == "Random_Forest":

            pipeline.fit(
                X_train,
                y_train,
                classifier__sample_weight=sample_weights
            )

        elif name == "MLP":

            pipeline.fit(
                X_train,
                y_train
            )

        else:

            pipeline.fit(
                X_train,
                y_train
            )

        training_time = time.time() - start

        start = time.time()

        y_pred = pipeline.predict(X_test)

        inference_time = time.time() - start

        joblib.dump(
            pipeline,
            os.path.join(model_dir, "model.pkl")
        )

        # Save validation and test predictions.

        val_pred = pipeline.predict(X_val)

        pd.DataFrame({
            "actual": y_val,
            "predicted": val_pred
        }).to_csv(
            os.path.join(model_dir, "validation_predictions.csv"),
            index=False
        )

        pd.DataFrame({
            "actual": y_test,
            "predicted": y_pred
        }).to_csv(
            os.path.join(model_dir, "test_predictions.csv"),
            index=False
        )

        evaluate_model(
            name,
            y_test,
            y_pred,
            model_dir,
            training_time,
            inference_time
        )

    joblib.dump(
        {"0": "Neutral", "1": "Hate Speech"},
        os.path.join(baseline_dir, "label_mapping.pkl")
    )


# ================================================================
# EXPERIMENT B
# FINE-TUNING PRETRAINED SPEECH TRANSFORMERS
# ================================================================

class AudioDataset(Dataset):

    def __init__(self, dataframe):

        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, idx):

        row = self.dataframe.iloc[idx]

        speech = load_audio(row["path"])

        return {
            "input_values": speech,
            "labels": int(row["binary_label"])
        }


class AudioCollator:

    def __init__(self, feature_extractor):

        self.feature_extractor = feature_extractor

    def __call__(self, features):

        inputs = [
            {"input_values": item["input_values"]}
            for item in features
        ]

        batch = self.feature_extractor.pad(
            inputs,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        batch["labels"] = torch.tensor(
            [item["labels"] for item in features],
            dtype=torch.long
        )

        return batch


class SpeechClassifier(nn.Module):

    def __init__(
        self,
        model_name,
        class_weights
    ):

        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(0.2)

        self.classifier = nn.Linear(
            hidden_size,
            2
        )

        self.register_buffer(
            "class_weights",
            torch.tensor(
                class_weights,
                dtype=torch.float32
            )
        )

    def forward(
        self,
        input_values,
        attention_mask=None,
        labels=None
    ):

        outputs = self.encoder(
            input_values=input_values,
            attention_mask=attention_mask
        )

        hidden = outputs.last_hidden_state

        # Correctly exclude padded frames when possible.

        if (
            attention_mask is not None
            and hasattr(
                self.encoder,
                "_get_feature_vector_attention_mask"
            )
        ):

            feature_mask = (
                self.encoder._get_feature_vector_attention_mask(
                    hidden.shape[1],
                    attention_mask
                )
            )

        elif attention_mask is not None:

            feature_mask = torch.nn.functional.interpolate(
                attention_mask.float().unsqueeze(1),
                size=hidden.shape[1],
                mode="nearest"
            ).squeeze(1).bool()

        else:

            feature_mask = torch.ones(
                hidden.shape[:2],
                dtype=torch.bool,
                device=hidden.device
            )

        mask = feature_mask.unsqueeze(-1).to(hidden.dtype)

        pooled = (
            (hidden * mask).sum(dim=1)
            /
            mask.sum(dim=1).clamp(min=1)
        )

        logits = self.classifier(
            self.dropout(pooled)
        )

        loss = None

        if labels is not None:

            loss = nn.functional.cross_entropy(
                logits,
                labels,
                weight=self.class_weights
            )

        return {
            "loss": loss,
            "logits": logits
        }


# ------------------------------------------------------------
# METRIC FUNCTION FOR HUGGING FACE TRAINER
# ------------------------------------------------------------

def transformer_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=1
    )

    return {

        "accuracy": accuracy_score(
            labels,
            predictions
        ),

        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "hate_precision": precision_score(
            labels,
            predictions,
            pos_label=1,
            zero_division=0
        ),

        "hate_recall": recall_score(
            labels,
            predictions,
            pos_label=1,
            zero_division=0
        ),

        "hate_f1": f1_score(
            labels,
            predictions,
            pos_label=1,
            zero_division=0
        )

    }


# ================================================================
# TRANSFORMER TRAINING LOOP
# ================================================================

if RUN_FINE_TUNING:

    print("\n" + "=" * 70)
    print("EXPERIMENT B: TRANSFORMER FINE-TUNING")
    print("=" * 70)

    transformer_root = os.path.join(
        OUT_DIR,
        "02_finetuned_transformers"
    )

    os.makedirs(
        transformer_root,
        exist_ok=True
    )

    train_dataset = AudioDataset(train_df)
    val_dataset = AudioDataset(val_df)
    test_dataset = AudioDataset(test_df)

    class_counts = np.bincount(
        train_df["binary_label"].to_numpy(),
        minlength=2
    )

    class_weights = (
        len(train_df)
        /
        (2 * class_counts)
    )

    print("\nClass weights:", class_weights)

    for model_key, model_name in TRANSFORMER_MODELS.items():

        print("\n" + "=" * 70)

        print("FINE-TUNING:", model_key)

        print("Checkpoint:", model_name)

        print("=" * 70)

        model_dir = os.path.join(
            transformer_root,
            model_key
        )

        os.makedirs(
            model_dir,
            exist_ok=True
        )

        # Save model configuration.

        save_json(
            {
                "model_key": model_key,
                "checkpoint": model_name,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "gradient_accumulation": GRADIENT_ACCUMULATION,
                "weight_decay": WEIGHT_DECAY,
                "maximum_audio_duration": MAX_DURATION,
                "sample_rate": TARGET_SR,
                "class_weights": class_weights.tolist(),
                "seed": SEED
            },
            os.path.join(model_dir, "configuration.json")
        )

        try:

            feature_extractor = AutoFeatureExtractor.from_pretrained(
                model_name
            )

            model = SpeechClassifier(
                model_name,
                class_weights
            )

            collator = AudioCollator(
                feature_extractor
            )

            training_args = TrainingArguments(

                output_dir=os.path.join(
                    model_dir,
                    "checkpoints"
                ),

                num_train_epochs=EPOCHS,

                per_device_train_batch_size=BATCH_SIZE,

                per_device_eval_batch_size=BATCH_SIZE,

                gradient_accumulation_steps=GRADIENT_ACCUMULATION,

                learning_rate=LEARNING_RATE,

                weight_decay=WEIGHT_DECAY,

                # transformers v5: warmup_ratio was removed; a float
                # < 1 in warmup_steps is treated as a ratio of total steps.
                warmup_steps=0.1,

                lr_scheduler_type="linear",

                eval_strategy="epoch",

                save_strategy="epoch",

                logging_strategy="steps",

                logging_steps=20,

                load_best_model_at_end=True,

                metric_for_best_model="eval_macro_f1",

                greater_is_better=True,

                save_total_limit=2,

                fp16=torch.cuda.is_available(),

                dataloader_num_workers=NUM_WORKERS,

                report_to="none",

                seed=SEED,

                data_seed=SEED,

            )

            trainer = Trainer(

                model=model,

                args=training_args,

                train_dataset=train_dataset,

                eval_dataset=val_dataset,

                data_collator=collator,

                compute_metrics=transformer_metrics,

                callbacks=[
                    EarlyStoppingCallback(
                        early_stopping_patience=2
                    )
                ]

            )

            # ------------------------------------------------
            # TRAIN
            # ------------------------------------------------

            start = time.time()

            train_output = trainer.train()

            training_time = time.time() - start

            # Save best model and feature extractor.

            trainer.save_model(
                os.path.join(model_dir, "best_model")
            )

            feature_extractor.save_pretrained(
                os.path.join(model_dir, "best_model")
            )

            # Save detailed training history.

            save_json(
                trainer.state.log_history,
                os.path.join(model_dir, "training_history.json")
            )

            save_json(
                train_output.metrics,
                os.path.join(model_dir, "training_metrics.json")
            )

            # ------------------------------------------------
            # VALIDATION EVALUATION
            # ------------------------------------------------

            validation_results = trainer.evaluate(
                eval_dataset=val_dataset
            )

            save_json(
                validation_results,
                os.path.join(model_dir, "validation_metrics.json")
            )

            # ------------------------------------------------
            # FINAL TEST EVALUATION
            # ------------------------------------------------

            start = time.time()

            predictions = trainer.predict(
                test_dataset
            )

            inference_time = time.time() - start

            y_pred = np.argmax(
                predictions.predictions,
                axis=1
            )

            y_true = test_df["binary_label"].to_numpy()

            # Save raw probabilities.

            probabilities = torch.softmax(
                torch.tensor(predictions.predictions),
                dim=1
            ).numpy()

            prediction_df = pd.DataFrame({

                "file": test_df["file"].tolist(),

                "actual": y_true,

                "predicted": y_pred,

                "neutral_probability": probabilities[:, 0],

                "hate_probability": probabilities[:, 1],

            })

            prediction_df.to_csv(
                os.path.join(model_dir, "test_predictions.csv"),
                index=False
            )

            # Save final evaluation.

            evaluate_model(
                model_key,
                y_true,
                y_pred,
                model_dir,
                training_time,
                inference_time
            )

            # Save final trainer prediction metrics.

            save_json(
                predictions.metrics,
                os.path.join(model_dir, "test_metrics.json")
            )

            print(
                f"\nCompleted {model_key} "
                f"in {training_time / 60:.2f} minutes"
            )

            del trainer
            del model
            del feature_extractor

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

        except Exception as exc:

            print(
                f"\n[ERROR] {model_key}: {exc}"
            )

            save_json(
                {
                    "model": model_key,
                    "error": str(exc)
                },
                os.path.join(model_dir, "error.json")
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ================================================================
# 9. FINAL MODEL COMPARISON
# ================================================================

print("\n" + "=" * 70)
print("FINAL RESEARCH RESULTS")
print("=" * 70)

if all_results:

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        "macro_f1",
        ascending=False
    )

    results_df.to_csv(
        os.path.join(
            OUT_DIR,
            "final_model_comparison.csv"
        ),
        index=False
    )

    print(
        results_df.to_string(index=False)
    )

    # ------------------------------------------------------------
    # COMPARISON GRAPH
    # ------------------------------------------------------------

    metrics_to_plot = [
        "accuracy",
        "macro_f1",
        "weighted_f1"
    ]

    for metric in metrics_to_plot:

        plt.figure(figsize=(12, 6))

        sns.barplot(
            data=results_df,
            x="model",
            y=metric
        )

        plt.xticks(rotation=30, ha="right")

        plt.ylabel(metric)

        plt.xlabel("Model")

        plt.title(
            f"Kannada Binary Classification - {metric}"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                OUT_DIR,
                f"comparison_{metric}.png"
            ),
            dpi=300
        )

        plt.close()

    best_model = results_df.iloc[0]["model"]

    print("\nBest model by Macro F1:", best_model)

else:

    print("No models completed successfully.")


# ================================================================
# 10. FINAL EXPERIMENT RECORD
# ================================================================

save_json(
    all_results,
    os.path.join(
        OUT_DIR,
        "all_experiment_results.json"
    )
)

print("\n" + "=" * 70)

print("EXPERIMENT COMPLETED")

print("Output directory:", OUT_DIR)

print("=" * 70)