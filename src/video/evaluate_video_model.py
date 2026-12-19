
from pathlib import Path
import csv
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import pandas as pd
import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]

FACE_DIR = ROOT / "data" / "processed" / "video" / "faces"
MODEL_PATH = ROOT / "models" / "video" / "efficientnet_b0_best.pth"

REPORT_DIR = ROOT / "reports" / "video"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 32


class TestDataset(Dataset):

    def __init__(self, manifest_path):

        with open(manifest_path, "r", encoding="utf-8") as file:
            self.records = list(csv.DictReader(file))

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image = Image.open(record["face_path"]).convert("RGB")
        image = self.transform(image)

        return image, int(record["label"]), record["video_id"]


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    manifest_path = FACE_DIR / "test_manifest.csv"

    if not manifest_path.exists():
        raise FileNotFoundError("Test manifest not found.")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 2
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print("Loaded:", MODEL_PATH)

    dataset = TestDataset(manifest_path)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Store predictions by video.
    video_results = defaultdict(list)

    with torch.inference_mode():

        for images, labels, video_ids in tqdm(
            loader,
            desc="Evaluating test faces"
        ):

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            fake_probabilities = probabilities[:, 1].cpu().numpy()

            for video_id, label, probability in zip(
                video_ids,
                labels.numpy(),
                fake_probabilities
            ):

                video_results[video_id].append({
                    "label": int(label),
                    "fake_probability": float(probability)
                })

    # Aggregate frame-level predictions into video-level predictions.
    rows = []

    for video_id, predictions in video_results.items():

        labels = [item["label"] for item in predictions]

        if len(set(labels)) != 1:
            raise ValueError(
                f"Inconsistent labels for video {video_id}"
            )

        actual_label = labels[0]

        average_fake_probability = float(
            np.mean([
                item["fake_probability"]
                for item in predictions
            ])
        )

        predicted_label = int(
            average_fake_probability >= 0.5
        )

        rows.append({
            "video_id": video_id,
            "actual": actual_label,
            "predicted": predicted_label,
            "fake_probability": average_fake_probability,
            "real_probability": 1 - average_fake_probability,
            "faces_evaluated": len(predictions)
        })

    results = pd.DataFrame(rows)

    y_true = results["actual"].values
    y_pred = results["predicted"].values
    y_prob = results["fake_probability"].values

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    auc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print("\n========== VIDEO-LEVEL TEST RESULTS ==========")

    print("Total test videos:", len(results))
    print("Real videos:", int((y_true == 0).sum()))
    print("Fake videos:", int((y_true == 1).sum()))

    print(f"\nAccuracy:          {accuracy * 100:.2f}%")
    print(f"Balanced Accuracy: {balanced_accuracy * 100:.2f}%")
    print(f"Precision:         {precision * 100:.2f}%")
    print(f"Fake Recall:       {recall * 100:.2f}%")
    print(f"F1 Score:          {f1 * 100:.2f}%")
    print(f"ROC-AUC:           {auc * 100:.2f}%")

    print("\nConfusion Matrix:")
    print("                 Predicted Real  Predicted Fake")
    print(f"Actual Real      {cm[0][0]:14d}  {cm[0][1]:14d}")
    print(f"Actual Fake      {cm[1][0]:14d}  {cm[1][1]:14d}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["REAL", "FAKE"],
            zero_division=0
        )
    )

    predictions_path = REPORT_DIR / "video_test_predictions.csv"
    results.to_csv(predictions_path, index=False)

    metrics_path = REPORT_DIR / "video_test_metrics.csv"

    pd.DataFrame([{
        "accuracy_percent": accuracy * 100,
        "balanced_accuracy_percent": balanced_accuracy * 100,
        "precision_percent": precision * 100,
        "fake_recall_percent": recall * 100,
        "f1_percent": f1 * 100,
        "roc_auc_percent": auc * 100,
        "test_videos": len(results)
    }]).to_csv(metrics_path, index=False)

    print("\nSaved predictions:", predictions_path)
    print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    main()
