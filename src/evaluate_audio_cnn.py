
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    ConfusionMatrixDisplay
)

from audio_cnn import AudioCNN

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "audio" / "fakefinder_audio_cnn_best.pth"
BATCH_DIR = ROOT / "data" / "processed" / "features" / "eval_batches"
REPORT_DIR = ROOT / "reports" / "evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Selected using development data
THRESHOLD = 0.45

# Separate output files to preserve original results
CONFUSION_MATRIX_PATH = REPORT_DIR / "official_confusion_matrix_threshold_045.png"
RESULTS_PATH = REPORT_DIR / "official_evaluation_results_threshold_045.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("FAKEFINDER AI - OFFICIAL EVALUATION")
print("=" * 65)

print("Classification threshold:", THRESHOLD)
print("Device:", device)

# ==========================================
# CHECK FILES
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not BATCH_DIR.exists():
    raise FileNotFoundError(f"Evaluation batches not found: {BATCH_DIR}")

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained CNN model...")

model = AudioCNN().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint loaded.")
print("Checkpoint epoch:", checkpoint["epoch"])

# ==========================================
# COLLECT PREDICTIONS
# ==========================================

all_labels = []
all_probabilities = []

batch_files = sorted(BATCH_DIR.glob("eval_batch_*.npz"))

if not batch_files:
    raise FileNotFoundError("No evaluation batches found.")

print("\nEvaluation batches:", len(batch_files))
print("Starting evaluation...\n")

with torch.no_grad():

    for batch_number, file in enumerate(batch_files, start=1):

        with np.load(file) as data:

            X = data["X"]
            y = data["y"]

            labels = (y == "spoof").astype(np.int64)

            for start in range(0, len(X), 64):

                end = min(start + 64, len(X))

                features = torch.from_numpy(
                    X[start:end].astype(np.float32)
                ).unsqueeze(1).to(device)

                outputs = model(features).squeeze(1)
                probabilities = torch.sigmoid(outputs)

                all_probabilities.extend(
                    probabilities.cpu().numpy()
                )

                all_labels.extend(labels[start:end])

        if batch_number % 10 == 0 or batch_number == len(batch_files):

            print(
                f"Processed {batch_number}/{len(batch_files)} batches",
                flush=True
            )

# ==========================================
# CALCULATE METRICS
# ==========================================

all_labels = np.asarray(all_labels)
all_probabilities = np.asarray(all_probabilities)

predictions = (
    all_probabilities >= THRESHOLD
).astype(int)

accuracy = accuracy_score(all_labels, predictions)

precision = precision_score(
    all_labels, predictions, zero_division=0
)

recall = recall_score(
    all_labels, predictions, zero_division=0
)

f1 = f1_score(
    all_labels, predictions, zero_division=0
)

auc = roc_auc_score(all_labels, all_probabilities)

cm = confusion_matrix(
    all_labels,
    predictions,
    labels=[0, 1]
)

# EER is calculated independently of the selected threshold
fpr, tpr, roc_thresholds = roc_curve(
    all_labels,
    all_probabilities
)

fnr = 1 - tpr

eer_index = np.nanargmin(np.abs(fpr - fnr))

eer = (fpr[eer_index] + fnr[eer_index]) / 2

# ==========================================
# PRINT RESULTS
# ==========================================

print("\n" + "=" * 65)
print("OFFICIAL EVALUATION RESULTS - THRESHOLD 0.45")
print("=" * 65)

print("Total samples:", len(all_labels))
print("Bonafide samples:", int(np.sum(all_labels == 0)))
print("Spoof samples:", int(np.sum(all_labels == 1)))

print("\nAccuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))
print("Equal Error Rate:", round(eer, 4))

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        predictions,
        labels=[0, 1],
        target_names=["Bonafide", "Spoof"],
        digits=4,
        zero_division=0
    )
)

print("Confusion Matrix:")
print(cm)

# ==========================================
# SAVE CONFUSION MATRIX
# ==========================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bonafide", "Spoof"]
)

disp.plot(cmap="Blues")

plt.title("FakeFinder AI - Official Evaluation (Threshold 0.45)")
plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=300
)

plt.close()

# ==========================================
# SAVE EVALUATION METRICS
# ==========================================

results = {
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "evaluation_samples": int(len(all_labels)),
    "bonafide_samples": int(np.sum(all_labels == 0)),
    "spoof_samples": int(np.sum(all_labels == 1)),
    "threshold": THRESHOLD,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(auc),
    "equal_error_rate": float(eer),
    "confusion_matrix": cm.tolist()
}

with open(RESULTS_PATH, "w") as f:
    json.dump(results, f, indent=4)

# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)

print("Confusion matrix saved:", CONFUSION_MATRIX_PATH)
print("Metrics saved:", RESULTS_PATH)

print("\nFAKEFINDER AI EVALUATION FINISHED!")
