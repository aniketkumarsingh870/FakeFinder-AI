
import sys
import numpy as np
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from audio_cnn import AudioCNN

MODEL_PATH = ROOT / "models" / "audio" / "fakefinder_audio_cnn_best.pth"
DEV_PATH = ROOT / "data" / "colab_transfer" / "balanced" / "dev_balanced.npz"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("FAKEFINDER AI - DEVELOPMENT THRESHOLD ANALYSIS")
print("=" * 65)

data = np.load(DEV_PATH)

X = data["X"]
y = data["y"]

model = AudioCNN().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded.")
print("Development samples:", len(X))

scores = []

with torch.no_grad():

    for start in range(0, len(X), 64):

        end = min(start + 64, len(X))

        features = torch.from_numpy(
            X[start:end].astype(np.float32)
        ).unsqueeze(1).to(device)

        logits = model(features).squeeze(1)
        probabilities = torch.sigmoid(logits)

        scores.extend(probabilities.cpu().numpy())

scores = np.asarray(scores)

y_true = (y == "spoof").astype(int)

print("\n" + "=" * 85)
print("DEVELOPMENT THRESHOLD RESULTS")
print("=" * 85)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1 Score':<12}"
)

best_threshold = 0
best_f1 = -1

for threshold in np.arange(0.10, 0.91, 0.05):

    predictions = (scores >= threshold).astype(int)

    tp = np.sum((y_true == 1) & (predictions == 1))
    tn = np.sum((y_true == 0) & (predictions == 0))
    fp = np.sum((y_true == 0) & (predictions == 1))
    fn = np.sum((y_true == 1) & (predictions == 0))

    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\n" + "=" * 65)
print("DEVELOPMENT SET BEST THRESHOLD")
print("=" * 65)

print("Best threshold:", round(float(best_threshold), 2))
print("Best development F1:", round(float(best_f1), 4))

print("\nDEVELOPMENT ANALYSIS COMPLETED!")
