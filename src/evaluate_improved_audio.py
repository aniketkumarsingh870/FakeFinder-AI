
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]

EVAL_DIR = ROOT / "eval_batches"
MODEL_PATH = ROOT / "models" / "audio" / "fakefinder_audio_cnn_full_improved.pth"

METADATA_PATH = ROOT / "metadata" / "metadata" / "asvspoof2019_la_metadata.csv"
OUTPUT_DIR = ROOT / "reports" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.50


def encode_labels(labels):
    labels = np.asarray(labels).reshape(-1)

    if labels.dtype.kind in ("U", "S", "O"):
        result = []

        for value in labels:
            label = str(value).strip().lower()

            if label in ("spoof", "fake"):
                result.append(1)
            elif label in ("bonafide", "bona-fide", "real", "genuine"):
                result.append(0)
            else:
                raise ValueError(f"Unknown label: {value}")

        return np.asarray(result, dtype=np.int64)

    return labels.astype(np.int64)


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from audio_cnn import AudioCNN

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    model = AudioCNN().to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    metadata = pd.read_csv(METADATA_PATH)

    eval_metadata = metadata[
        metadata["split"].astype(str).str.lower() == "eval"
    ][["audio_id", "attack_id", "label", "split"]].copy()

    eval_metadata["audio_id"] = eval_metadata["audio_id"].astype(str)

    if eval_metadata["audio_id"].duplicated().any():
        raise ValueError("Duplicate audio IDs in evaluation metadata")

    all_ids = []
    all_labels = []
    all_scores = []

    files = sorted(EVAL_DIR.glob("eval_batch_*.npz"))

    if not files:
        raise FileNotFoundError(f"No batches found in {EVAL_DIR}")

    print("Evaluation batches:", len(files))

    with torch.inference_mode():
        for batch_number, file_path in enumerate(files, 1):

            with np.load(file_path) as data:
                X = data["X"]
                y = encode_labels(data["y"])
                ids = data["ids"].astype(str)

            if len(X) != len(y) or len(X) != len(ids):
                raise ValueError(f"X/y/IDs mismatch: {file_path.name}")

            for start in range(0, len(X), 32):
                end = min(start + 32, len(X))

                features = torch.from_numpy(
                    np.asarray(X[start:end], dtype=np.float32)
                ).unsqueeze(1).to(DEVICE)

                logits = model(features).reshape(-1)
                probabilities = torch.sigmoid(logits)

                all_scores.extend(probabilities.cpu().numpy())
                all_labels.extend(y[start:end])
                all_ids.extend(ids[start:end])

            if batch_number % 10 == 0 or batch_number == len(files):
                print(f"Processed {batch_number}/{len(files)} batches")

    results = pd.DataFrame({
        "audio_id": all_ids,
        "actual_label": np.asarray(all_labels, dtype=np.int64),
        "spoof_probability": np.asarray(all_scores, dtype=np.float64),
    })

    if results["audio_id"].duplicated().any():
        raise ValueError("Duplicate audio IDs in predictions")

    results["predicted_label"] = (
        results["spoof_probability"] >= THRESHOLD
    ).astype(int)

    results = results.merge(
        eval_metadata[["audio_id", "attack_id"]],
        on="audio_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if (results["_merge"] != "both").any():
        missing = results.loc[
            results["_merge"] != "both", "audio_id"
        ].head(10).tolist()

        raise ValueError(f"Some audio IDs missing from metadata: {missing}")

    results.drop(columns=["_merge"], inplace=True)

    if len(results) != 71237:
        raise ValueError(f"Expected 71237 predictions, got {len(results)}")

    # Save individual predictions
    prediction_path = OUTPUT_DIR / "improved_model_eval_predictions.csv"
    results.to_csv(prediction_path, index=False)

    # Attack-wise spoof recall
    spoof_results = results[results["actual_label"] == 1].copy()

    attack_results = spoof_results.groupby("attack_id").agg(
        total=("audio_id", "count"),
        detected=("predicted_label", "sum"),
        mean_score=("spoof_probability", "mean"),
    ).reset_index()

    attack_results["missed"] = (
        attack_results["total"] - attack_results["detected"]
    )

    attack_results["recall_percent"] = (
        attack_results["detected"] /
        attack_results["total"] * 100
    )

    attack_results = attack_results.sort_values("attack_id")

    attack_path = OUTPUT_DIR / "improved_model_attack_wise_results.csv"
    attack_results.to_csv(attack_path, index=False)

    y_true = results["actual_label"].to_numpy()
    scores = results["spoof_probability"].to_numpy()
    predictions = results["predicted_label"].to_numpy()

    print("\n========== IMPROVED MODEL EVALUATION ==========")
    print("Samples:", len(results))
    print("Accuracy:", accuracy_score(y_true, predictions))
    print("Balanced accuracy:", balanced_accuracy_score(y_true, predictions))
    print("Precision:", precision_score(y_true, predictions, zero_division=0))
    print("Spoof recall:", recall_score(y_true, predictions, zero_division=0))
    print("F1:", f1_score(y_true, predictions, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_true, scores))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nAttack-wise results:")
    print(attack_results.to_string(index=False))

    print("\nSaved predictions:", prediction_path)
    print("Saved attack results:", attack_path)
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
