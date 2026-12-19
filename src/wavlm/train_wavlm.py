
import os
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.signal import resample_poly
from transformers import AutoModel, AutoFeatureExtractor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

METADATA = (
    ROOT / "metadata" / "metadata" /
    "asvspoof2019_la_metadata.csv"
)

RAW_ROOT = (
    ROOT / "data" / "raw" / "audio" /
    "asvspoof2019" / "LA" / "LA"
)

OUTPUT = ROOT / "models" / "audio" / "wavlm"
CACHE = ROOT / "data" / "processed" / "wavlm_embeddings"

MODEL_NAME = "microsoft/wavlm-base"
SAMPLE_RATE = 16000
MAX_SECONDS = 4
BATCH_SIZE = 4
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. AUDIO LOADING
# ============================================================

def get_audio_path(row):
    audio_id = str(row["audio_id"])
    split = str(row["split"]).lower()

    filename = audio_id + ".flac"

    # First try the path stored in metadata.
    stored_path = str(row["audio_path"]).replace("\\", "/")
    path = Path(stored_path)

    if path.is_absolute() and path.exists():
        return path

    candidate = ROOT / path

    if candidate.exists():
        return candidate

    # Fallback: construct path using dataset directory.
    split_folder = (
        "ASVspoof2019_LA_train"
        if split == "train"
        else "ASVspoof2019_LA_dev"
    )

    candidate = RAW_ROOT / split_folder / "flac" / filename

    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        f"Audio not found: {audio_id}\n"
        f"Tried: {stored_path}\n"
        f"Tried: {candidate}"
    )


def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32")

    # Convert stereo to mono.
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample to 16 kHz.
    if sr != SAMPLE_RATE:
        from math import gcd
        common = gcd(sr, SAMPLE_RATE)

        audio = resample_poly(
            audio,
            SAMPLE_RATE // common,
            sr // common
        ).astype(np.float32)

    # Limit audio length to 4 seconds.
    max_samples = SAMPLE_RATE * MAX_SECONDS
    audio = audio[:max_samples]

    # Avoid empty audio.
    if len(audio) == 0:
        raise ValueError(f"Empty audio file: {path}")

    return audio.astype(np.float32)


# ============================================================
# 3. EXTRACT WAVLM EMBEDDINGS
# ============================================================

@torch.inference_mode()
def extract_embeddings(split, metadata, wavlm, extractor):

    cache_file = CACHE / f"{split}_embeddings.npz"

    # Reuse completed embeddings.
    if cache_file.exists():
        print(f"\nLoading cached {split} embeddings...")
        data = np.load(cache_file)

        X = data["X"]
        y = data["y"]

        print("Cached shape:", X.shape)
        return X, y

    print(f"\nExtracting {split} embeddings...")

    embeddings = []
    labels = []

    rows = metadata[
        metadata["split"].str.lower() == split
    ].reset_index(drop=True)

    total = len(rows)

    for start in range(0, total, BATCH_SIZE):

        batch_rows = rows.iloc[start:start + BATCH_SIZE]

        audios = []
        batch_labels = []

        for _, row in batch_rows.iterrows():

            path = get_audio_path(row)
            audio = load_audio(path)

            audios.append(audio)

            label = str(row["label"]).strip().lower()

            if label == "bonafide":
                batch_labels.append(0)
            elif label == "spoof":
                batch_labels.append(1)
            else:
                raise ValueError(f"Unknown label: {label}")

        inputs = extractor(
            audios,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = wavlm(**inputs)

        hidden = outputs.last_hidden_state

        # Correctly exclude padded frames during pooling.
        if "attention_mask" in inputs:
            mask = F.interpolate(
                inputs["attention_mask"].unsqueeze(1).float(),
                size=hidden.shape[1],
                mode="nearest"
            ).squeeze(1)

            pooled = (
                (hidden * mask.unsqueeze(-1)).sum(dim=1)
                / mask.sum(dim=1, keepdim=True).clamp(min=1)
            )
        else:
            pooled = hidden.mean(dim=1)

        embeddings.append(
            pooled.cpu().numpy().astype(np.float32)
        )

        labels.extend(batch_labels)

        completed = min(start + BATCH_SIZE, total)

        if completed % 100 == 0 or completed == total:
            print(f"{split}: {completed}/{total} recordings")

    X = np.concatenate(embeddings, axis=0)
    y = np.asarray(labels, dtype=np.int64)

    CACHE.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        cache_file,
        X=X,
        y=y
    )

    print(f"Saved embeddings: {cache_file}")
    print("Embedding shape:", X.shape)

    return X, y


# ============================================================
# 4. CLASSIFICATION MODEL
# ============================================================

class WavLMClassifier(nn.Module):

    def __init__(self, input_dim=768):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


# ============================================================
# 5. TRAIN CLASSIFIER
# ============================================================

def train_classifier(X_train, y_train, X_dev, y_dev):

    print("\nStarting classifier training...")

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_dev = torch.tensor(X_dev, dtype=torch.float32)
    y_dev = torch.tensor(y_dev, dtype=torch.float32)

    train_dataset = torch.utils.data.TensorDataset(
        X_train, y_train
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=256,
        shuffle=True
    )

    model = WavLMClassifier(
        input_dim=X_train.shape[1]
    ).to(DEVICE)

    # Compensate for class imbalance.
    positives = y_train.sum().item()
    negatives = len(y_train) - positives

    pos_weight = torch.tensor(
        [negatives / max(positives, 1)],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_loss = float("inf")
    patience = 5
    no_improvement = 0

    OUTPUT.mkdir(parents=True, exist_ok=True)

    best_path = OUTPUT / "wavlm_best_classifier.pth"

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Development validation.
        model.eval()

        with torch.no_grad():
            dev_logits = model(X_dev.to(DEVICE))
            dev_loss = criterion(
                dev_logits,
                y_dev.to(DEVICE)
            ).item()

        train_loss = total_loss / max(len(train_loader), 1)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Dev Loss: {dev_loss:.4f}"
        )

        if dev_loss < best_loss:

            best_loss = dev_loss
            no_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": X_train.shape[1],
                    "model_name": MODEL_NAME,
                    "sample_rate": SAMPLE_RATE,
                    "max_seconds": MAX_SECONDS
                },
                best_path
            )

            print("  Best model saved.")

        else:
            no_improvement += 1

        if no_improvement >= patience:
            print("Early stopping.")
            break

    print("\nBest classifier:", best_path)

    return best_path


# ============================================================
# 6. FINAL DEVELOPMENT EVALUATION
# ============================================================

def evaluate_model(model_path, X_dev, y_dev):

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = WavLMClassifier(
        input_dim=checkpoint["input_dim"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():
        logits = model(
            torch.tensor(
                X_dev,
                dtype=torch.float32,
                device=DEVICE
            )
        )

        probabilities = torch.sigmoid(logits).cpu().numpy()

    predictions = (probabilities >= 0.5).astype(int)

    print("\n========== DEVELOPMENT RESULTS ==========")

    print("Accuracy:", accuracy_score(y_dev, predictions))
    print("Balanced Accuracy:", balanced_accuracy_score(y_dev, predictions))
    print("Precision:", precision_score(y_dev, predictions, zero_division=0))
    print("Recall:", recall_score(y_dev, predictions, zero_division=0))
    print("F1 Score:", f1_score(y_dev, predictions, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_dev, probabilities))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_dev, predictions))

    np.savez_compressed(
        OUTPUT / "wavlm_dev_predictions.npz",
        probabilities=probabilities,
        predictions=predictions,
        labels=y_dev
    )


# ============================================================
# 7. MAIN
# ============================================================

def main():

    set_seed()

    print("====================================")
    print("       FAKEFINDER AI - WAVLM")
    print("====================================")

    print("Project:", ROOT)
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not METADATA.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found: {METADATA}"
        )

    metadata = pd.read_csv(METADATA)

    required = {
        "audio_id",
        "label",
        "split",
        "audio_path"
    }

    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    metadata["split"] = metadata["split"].astype(str).str.lower()
    metadata["label"] = metadata["label"].astype(str).str.lower()

    print("\nDataset summary:")
    print(
        metadata.groupby(["split", "label"]).size()
    )

    print("\nLoading pretrained WavLM...")

    extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    wavlm = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    # Freeze the entire pretrained encoder.
    wavlm.eval()

    for parameter in wavlm.parameters():
        parameter.requires_grad = False

    print("WavLM loaded and frozen.")

    # Extract embeddings from training and development data.
    X_train, y_train = extract_embeddings(
        "train", metadata, wavlm, extractor
    )

    X_dev, y_dev = extract_embeddings(
        "dev", metadata, wavlm, extractor
    )

    # Release encoder memory before classifier training.
    del wavlm

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    model_path = train_classifier(
        X_train, y_train, X_dev, y_dev
    )

    evaluate_model(
        model_path, X_dev, y_dev
    )

    print("\n====================================")
    print("WAVLM TRAINING PIPELINE COMPLETED")
    print("====================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Optional debugging limit per class; 0 means use all data."
    )

    args = parser.parse_args()

    main()
