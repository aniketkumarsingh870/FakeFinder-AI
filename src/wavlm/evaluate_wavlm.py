
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoModel, AutoFeatureExtractor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# Import our existing WavLM training functions.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "wavlm"))

import train_wavlm as training

DEVICE = training.DEVICE
MODEL_NAME = training.MODEL_NAME
OUTPUT = training.OUTPUT
METADATA = training.METADATA

MODEL_PATH = OUTPUT / "wavlm_best_classifier.pth"
RESULTS_DIR = ROOT / "reports" / "wavlm"

def main():

    print("=" * 55)
    print("FAKEFINDER AI - WAVLM UNSEEN ATTACK EVALUATION")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    metadata = pd.read_csv(METADATA)
    metadata["split"] = metadata["split"].astype(str).str.lower()
    metadata["label"] = metadata["label"].astype(str).str.lower()

    eval_df = metadata[
        metadata["split"] == "eval"
    ].reset_index(drop=True)

    print("\nEvaluation recordings:", len(eval_df))
    print("Attack distribution:")
    print(eval_df["attack_id"].value_counts(dropna=False).sort_index())

    # Load trained classifier.
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    classifier = training.WavLMClassifier(
        input_dim=checkpoint["input_dim"]
    ).to(DEVICE)

    classifier.load_state_dict(
        checkpoint["model_state_dict"]
    )
    classifier.eval()

    # Load frozen WavLM encoder.
    print("\nLoading WavLM encoder...")

    extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    encoder = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    encoder.eval()

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    # Extract embeddings from official evaluation recordings.
    print("\nExtracting evaluation embeddings...")

    X_eval, y_eval = training.extract_embeddings(
        "eval",
        metadata,
        encoder,
        extractor
    )

    del encoder

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # Predict in batches to avoid GPU memory issues.
    print("\nGenerating predictions...")

    probabilities = []

    with torch.inference_mode():

        for start in range(0, len(X_eval), 512):

            batch = torch.tensor(
                X_eval[start:start + 512],
                dtype=torch.float32,
                device=DEVICE
            )

            logits = classifier(batch)
            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= 0.5).astype(int)

    # Overall evaluation.
    print("\n" + "=" * 45)
    print("OFFICIAL EVALUATION RESULTS")
    print("=" * 45)

    print(f"Accuracy:           {accuracy_score(y_eval, predictions):.4f}")
    print(f"Balanced Accuracy:  {balanced_accuracy_score(y_eval, predictions):.4f}")
    print(f"Precision:          {precision_score(y_eval, predictions, zero_division=0):.4f}")
    print(f"Spoof Recall:       {recall_score(y_eval, predictions, zero_division=0):.4f}")
    print(f"F1 Score:           {f1_score(y_eval, predictions, zero_division=0):.4f}")
    print(f"ROC-AUC:            {roc_auc_score(y_eval, probabilities):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_eval, predictions))

    # Equal Error Rate.
    fpr, tpr, thresholds = roc_curve(y_eval, probabilities)
    fnr = 1 - tpr
    eer_index = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_index] + fnr[eer_index]) / 2

    print(f"\nApproximate EER: {eer:.4f}")
    print(f"EER Threshold: {thresholds[eer_index]:.4f}")

    # Per-attack spoof recall.
    results = eval_df.copy()
    results["actual"] = y_eval
    results["probability_spoof"] = probabilities
    results["predicted"] = predictions

    attack_results = []

    for attack_id, group in results.groupby("attack_id"):

        spoof_group = group[group["actual"] == 1]

        if len(spoof_group) == 0:
            continue

        attack_recall = (
            (spoof_group["predicted"] == 1).mean() * 100
        )

        attack_results.append({
            "attack_id": attack_id,
            "total_recordings": len(group),
            "spoof_recordings": len(spoof_group),
            "detected_spoof": int(
                (spoof_group["predicted"] == 1).sum()
            ),
            "spoof_recall_percent": attack_recall
        })

    attack_df = pd.DataFrame(attack_results)

    print("\n" + "=" * 55)
    print("ATTACK-WISE SPOOF DETECTION")
    print("=" * 55)

    print(attack_df.to_string(index=False))

    # Save results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    attack_df.to_csv(
        RESULTS_DIR / "wavlm_attack_wise_results.csv",
        index=False
    )

    results.to_csv(
        RESULTS_DIR / "wavlm_eval_predictions.csv",
        index=False
    )

    np.savez_compressed(
        RESULTS_DIR / "wavlm_eval_results.npz",
        probabilities=probabilities,
        predictions=predictions,
        labels=y_eval
    )

    print("\nResults saved in:", RESULTS_DIR)
    print("\nWAVLM EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
