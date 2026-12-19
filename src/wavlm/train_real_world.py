
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS = ROOT / "data/processed/wavlm_embeddings/real_world_embeddings.npz"
SPLIT_DIR = ROOT / "data/processed/metadata/real_world_splits"

MODEL_DIR = ROOT / "models/audio/wavlm"
REPORT_DIR = ROOT / "reports/wavlm/real_world"

MODEL_OUT = MODEL_DIR / "wavlm_real_world_experimental.pth"

SEED = 42
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.0003
PATIENCE = 6

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class AudioClassifier(nn.Module):

    def __init__(self, input_dim=768):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


def load_split(csv_path, embeddings, labels, paths):

    df = pd.read_csv(csv_path)

    path_to_index = {
        str(Path(p).resolve()): i
        for i, p in enumerate(paths)
    }

    indices = []

    for path in df["audio_path"]:

        p = Path(str(path))

        if not p.is_absolute():
            p = ROOT / p

        key = str(p.resolve())

        if key not in path_to_index:
            raise ValueError(f"Embedding missing for: {key}")

        indices.append(path_to_index[key])

    return (
        torch.tensor(embeddings[indices], dtype=torch.float32),
        torch.tensor(labels[indices], dtype=torch.float32)
    )


def evaluate(model, loader):

    model.eval()

    y_true = []
    y_prob = []

    with torch.inference_mode():

        for X, y in loader:

            X = X.to(DEVICE)

            logits = model(X)
            probs = torch.sigmoid(logits)

            y_true.extend(y.numpy().tolist())
            y_prob.extend(probs.cpu().numpy().tolist())

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)

    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "spoof_recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }


def main():

    set_seed()

    print("========== REAL-WORLD CLASSIFIER TRAINING ==========")
    print("Device:", DEVICE)

    if not EMBEDDINGS.exists():
        raise FileNotFoundError(EMBEDDINGS)

    data = np.load(EMBEDDINGS)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    paths = data["audio_paths"]

    print("Embeddings:", X.shape)

    train_csv = SPLIT_DIR / "train.csv"
    test_csv = SPLIT_DIR / "test.csv"
    live_csv = SPLIT_DIR / "live_holdout.csv"

    X_train_all, y_train_all = load_split(
        train_csv, X, y, paths
    )

    X_test, y_test = load_split(
        test_csv, X, y, paths
    )

    X_live, y_live = load_split(
        live_csv, X, y, paths
    )

    indices = np.arange(len(y_train_all))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train_all.numpy()
    )

    train_dataset = TensorDataset(
        X_train_all[train_idx],
        y_train_all[train_idx]
    )

    val_dataset = TensorDataset(
        X_train_all[val_idx],
        y_train_all[val_idx]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=BATCH_SIZE
    )

    live_loader = DataLoader(
        TensorDataset(X_live, y_live),
        batch_size=BATCH_SIZE
    )

    model = AudioClassifier().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        model.eval()
        val_loss = 0.0

        with torch.inference_mode():

            for batch_X, batch_y in val_loader:

                batch_X = batch_X.to(DEVICE)
                batch_y = batch_y.to(DEVICE)

                logits = model(batch_X)

                val_loss += criterion(
                    logits, batch_y
                ).item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss
            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("Training failed.")

    model.load_state_dict(best_state)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": 768,
            "model_name": "microsoft/wavlm-base",
            "training_type": "real_world_experimental",
            "threshold": 0.5,
            "seed": SEED
        },
        MODEL_OUT
    )

    print("\nSaved experimental model:", MODEL_OUT)

    test_metrics = evaluate(model, test_loader)
    live_metrics = evaluate(model, live_loader)

    print("\n========== DOWNLOADED TEST RESULTS ==========")

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\n========== LIVE HOLDOUT RESULTS ==========")

    for key, value in live_metrics.items():
        print(f"{key}: {value}")

    pd.DataFrame([
        {"evaluation": "downloaded_test", **test_metrics},
        {"evaluation": "live_holdout", **live_metrics}
    ]).to_csv(
        REPORT_DIR / "real_world_metrics.csv",
        index=False
    )

    print("\nMetrics saved successfully.")


if __name__ == "__main__":
    main()
