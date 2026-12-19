
import sys
import numpy as np
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_cnn import AudioCNN

MODEL_PATH = ROOT / "models" / "audio" / "fakefinder_audio_cnn_best.pth"
BATCH_DIR = ROOT / "data" / "processed" / "features" / "eval_batches"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("FAKEFINDER AI - DETAILED PREDICTION DIAGNOSTICS")
print("=" * 65)
print("Device:", device)

model = AudioCNN().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint loaded. Epoch:", checkpoint["epoch"])

bonafide_scores = []
spoof_scores = []

batch_files = sorted(BATCH_DIR.glob("eval_batch_*.npz"))

print("Total evaluation batches:", len(batch_files))

with torch.no_grad():

    for batch_number, file in enumerate(batch_files, start=1):

        with np.load(file) as data:
            X = data["X"]
            y = data["y"]

            for start in range(0, len(X), 64):

                end = min(start + 64, len(X))

                features = torch.from_numpy(
                    X[start:end].astype(np.float32)
                ).unsqueeze(1).to(device)

                logits = model(features).squeeze(1)
                probabilities = torch.sigmoid(logits).cpu().numpy()

                labels = y[start:end]

                for label, score in zip(labels, probabilities):

                    if label == "bonafide":
                        bonafide_scores.append(float(score))

                    elif label == "spoof":
                        spoof_scores.append(float(score))

        if batch_number % 10 == 0 or batch_number == len(batch_files):
            print(
                f"Processed {batch_number}/{len(batch_files)} batches",
                flush=True
            )

bonafide_scores = np.asarray(bonafide_scores)
spoof_scores = np.asarray(spoof_scores)

# ------------------------------------------
# SCORE DISTRIBUTION
# ------------------------------------------

percentiles = [0, 10, 25, 50, 75, 90, 95, 99, 100]

print("\n" + "=" * 65)
print("BONAFIDE SCORE DISTRIBUTION")
print("=" * 65)

for p in percentiles:
    print(f"{p:>3}th percentile: {np.percentile(bonafide_scores, p):.6f}")

print("\n" + "=" * 65)
print("SPOOF SCORE DISTRIBUTION")
print("=" * 65)

for p in percentiles:
    print(f"{p:>3}th percentile: {np.percentile(spoof_scores, p):.6f}")

# ------------------------------------------
# THRESHOLD ANALYSIS
# ------------------------------------------

print("\n" + "=" * 90)
print("THRESHOLD PERFORMANCE ANALYSIS")
print("=" * 90)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1 Score':<12}"
    f"{'Missed Spoof':<15}"
)

y_true = np.concatenate([
    np.zeros(len(bonafide_scores), dtype=int),
    np.ones(len(spoof_scores), dtype=int)
])

all_scores = np.concatenate([
    bonafide_scores,
    spoof_scores
])

for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:

    predictions = (all_scores >= threshold).astype(int)

    tp = np.sum((y_true == 1) & (predictions == 1))
    tn = np.sum((y_true == 0) & (predictions == 0))
    fp = np.sum((y_true == 0) & (predictions == 1))
    fn = np.sum((y_true == 1) & (predictions == 0))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
        f"{fn:<15}"
    )

# ------------------------------------------
# FINAL SUMMARY
# ------------------------------------------

print("\n" + "=" * 65)
print("DIAGNOSTIC SUMMARY")
print("=" * 65)

print("Bonafide recordings:", len(bonafide_scores))
print("Spoof recordings:", len(spoof_scores))
print("Total recordings:", len(y_true))

print("Bonafide mean:", np.mean(bonafide_scores))
print("Spoof mean:", np.mean(spoof_scores))

print("\nDETAILED DIAGNOSTICS COMPLETED!")
