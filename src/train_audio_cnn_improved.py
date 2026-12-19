
import sys
import re
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_DIR = ROOT / "train"
DEV_DIR = ROOT / "dev"

CHECKPOINT_DIR = ROOT / "models" / "audio"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "fakefinder_audio_cnn_full_improved.pth"

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
PATIENCE = 5
NUM_WORKERS = 0

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

sys.path.insert(0, str(ROOT / "src"))
from audio_cnn import AudioCNN


# --------------------------------------------------
# 2. LABEL ENCODING
# --------------------------------------------------

def encode_labels(raw_labels):
    raw_labels = np.asarray(raw_labels).reshape(-1)

    if raw_labels.dtype.kind in ("U", "S", "O"):
        encoded = []

        for value in raw_labels:
            label = str(value).strip().lower()

            if label in ("spoof", "fake"):
                encoded.append(1)
            elif label in ("bonafide", "bona-fide", "real", "genuine"):
                encoded.append(0)
            else:
                raise ValueError(f"Unknown label: {value}")

        return np.asarray(encoded, dtype=np.int64)

    unique = set(np.unique(raw_labels).tolist())

    if not unique.issubset({0, 1}):
        raise ValueError(f"Unexpected numeric labels: {unique}")

    # Numeric convention: 1 = spoof, 0 = bonafide
    return raw_labels.astype(np.int64)


# --------------------------------------------------
# 3. MEMORY-MAPPED BATCH DATASET
# --------------------------------------------------

class AudioFeatureDataset(Dataset):

    def __init__(self, folder, split):

        self.folder = Path(folder)
        self.split = split

        self.x_files = sorted(
            self.folder.glob(f"X_{split}_batch_*.npy"),
            key=lambda p: int(re.search(r"batch_(\d+)", p.name).group(1))
        )

        self.y_files = sorted(
            self.folder.glob(f"y_{split}_batch_*.npy"),
            key=lambda p: int(re.search(r"batch_(\d+)", p.name).group(1))
        )

        if not self.x_files or len(self.x_files) != len(self.y_files):
            raise RuntimeError(
                f"Missing or mismatched X/y batches in {self.folder}"
            )

        self.x_arrays = []
        self.y_arrays = []
        self.offsets = [0]

        for x_path, y_path in zip(self.x_files, self.y_files):

            x = np.load(x_path, mmap_mode="r")
            y_raw = np.load(y_path, mmap_mode="r")
            y = encode_labels(y_raw)

            if len(x) != len(y):
                raise ValueError(f"Sample count mismatch: {x_path.name}")

            if x.ndim != 3 or x.shape[1:] != (128, 251):
                raise ValueError(
                    f"Unexpected feature shape in {x_path.name}: {x.shape}"
                )

            self.x_arrays.append(x)
            self.y_arrays.append(y)

            self.offsets.append(self.offsets[-1] + len(y))

        self.labels = np.concatenate(self.y_arrays)

        print(
            f"{split.upper()}: {len(self.labels)} samples | "
            f"Bonafide: {(self.labels == 0).sum()} | "
            f"Spoof: {(self.labels == 1).sum()}"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        batch_index = np.searchsorted(
            self.offsets, index, side="right"
        ) - 1

        local_index = index - self.offsets[batch_index]

        feature = np.array(
            self.x_arrays[batch_index][local_index],
            dtype=np.float32,
            copy=True
        )

        label = int(self.y_arrays[batch_index][local_index])

        feature = torch.from_numpy(feature).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.float32)

        return feature, label


# --------------------------------------------------
# 4. VALIDATION
# --------------------------------------------------

def validate(model, loader, criterion):

    model.eval()

    all_labels = []
    all_scores = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            with autocast(enabled=USE_AMP):
                logits = model(features).reshape(-1)
                loss = criterion(logits, labels)

            probabilities = torch.sigmoid(logits)

            total_loss += loss.item() * len(labels)
            total_samples += len(labels)

            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(probabilities.cpu().numpy())

    y_true = np.asarray(all_labels, dtype=np.int64)
    scores = np.asarray(all_scores)
    predictions = (scores >= 0.5).astype(np.int64)

    auc = roc_auc_score(y_true, scores)

    metrics = {
        "loss": total_loss / total_samples,
        "auc": auc,
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ),
    }

    return metrics


# --------------------------------------------------
# 5. MAIN TRAINING
# --------------------------------------------------

def main():

    print("\n========== FAKEFINDER AI TRAINING ==========")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3), 2
            ),
            "GB"
        )

    train_dataset = AudioFeatureDataset(TRAIN_DIR, "train")
    dev_dataset = AudioFeatureDataset(DEV_DIR, "dev")

    # Balance the classes through sampling, without deleting data.
    class_counts = np.bincount(train_dataset.labels, minlength=2)

    sample_weights = 1.0 / class_counts[train_dataset.labels]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_dataset),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP
    )

    model = AudioCNN().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    scaler = GradScaler(enabled=USE_AMP)

    best_auc = -1.0
    epochs_without_improvement = 0

    print("\nStarting full-dataset training...")
    print("Training samples:", len(train_dataset))
    print("Development samples:", len(dev_dataset))
    print("Batch size:", BATCH_SIZE)
    print("Mixed precision:", USE_AMP)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        total_samples = 0

        for batch_index, (features, labels) in enumerate(train_loader):

            features = features.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=USE_AMP):
                logits = model(features).reshape(-1)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * len(labels)
            total_samples += len(labels)

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Batch {batch_index + 1}/{len(train_loader)} | "
                    f"Loss {loss.item():.4f}"
                )

        train_loss = running_loss / total_samples

        metrics = validate(model, dev_loader, criterion)

        scheduler.step(metrics["loss"])

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {metrics['loss']:.4f}")
        print(f"Validation AUC: {metrics['auc']:.5f}")
        print(
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")
        print("Confusion matrix:")
        print(metrics["confusion_matrix"])
        print("Learning rate:", optimizer.param_groups[0]["lr"])

        # Preserve the best model using validation ROC-AUC.
        if metrics["auc"] > best_auc:

            best_auc = metrics["auc"]
            epochs_without_improvement = 0

            torch.save(model.state_dict(), BEST_MODEL_PATH)

            print("BEST MODEL SAVED:", BEST_MODEL_PATH)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\n========== TRAINING COMPLETED ==========")
    print("Best validation AUC:", best_auc)
    print("Best checkpoint:", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()
