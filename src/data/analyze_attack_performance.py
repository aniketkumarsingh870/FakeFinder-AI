
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from audio_cnn import AudioCNN

MODEL_PATH = ROOT / "models" / "audio" / "fakefinder_audio_cnn_best.pth"
BATCH_DIR = ROOT / "data" / "processed" / "features" / "eval_batches"
METADATA_PATH = ROOT / "data" / "processed" / "metadata" / "asvspoof2019_la_metadata.csv"

THRESHOLD = 0.50
BATCH_SIZE = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("FAKEFINDER AI - ATTACK-WISE PERFORMANCE ANALYSIS")
print("=" * 65)

# Load evaluation metadata
metadata = pd.read_csv(METADATA_PATH)

eval_metadata = metadata[
    (metadata["split"] == "eval") &
    (metadata["label"] == "spoof")
].copy()

attack_lookup = dict(
    zip(eval_metadata["audio_id"], eval_metadata["attack_id"])
)

print("Evaluation spoof recordings:", len(eval_metadata))
print("Attack categories:", sorted(eval_metadata["attack_id"].unique()))

# Load model
model = AudioCNN().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model checkpoint loaded.")
print("Evaluation threshold:", THRESHOLD)

# Store attack-wise statistics
results = defaultdict(lambda: {
    "total": 0,
    "detected": 0,
    "missed": 0,
    "scores": []
})

batch_files = sorted(BATCH_DIR.glob("eval_batch_*.npz"))

print("Total feature batches:", len(batch_files))
print("\nStarting analysis...\n")

total_spoof_processed = 0

with torch.no_grad():

    for batch_number, file in enumerate(batch_files, start=1):

        with np.load(file) as data:

            X = data["X"]
            y = data["y"]
            ids = data["ids"]

            for start in range(0, len(X), BATCH_SIZE):

                end = min(start + BATCH_SIZE, len(X))

                features = torch.from_numpy(
                    X[start:end].astype(np.float32)
                ).unsqueeze(1).to(device)

                logits = model(features).squeeze(1)
                scores = torch.sigmoid(logits).cpu().numpy()

                labels = y[start:end]
                audio_ids = ids[start:end]

                for label, audio_id, score in zip(
                    labels, audio_ids, scores
                ):

                    if label != "spoof":
                        continue

                    audio_id = str(audio_id)

                    attack_id = attack_lookup.get(audio_id)

                    if attack_id is None:
                        raise ValueError(
                            f"Attack ID not found for audio: {audio_id}"
                        )

                    attack_id = str(attack_id)

                    results[attack_id]["total"] += 1
                    results[attack_id]["scores"].append(float(score))

                    if score >= THRESHOLD:
                        results[attack_id]["detected"] += 1
                    else:
                        results[attack_id]["missed"] += 1

                    total_spoof_processed += 1

        if batch_number % 10 == 0 or batch_number == len(batch_files):
            print(
                f"Processed {batch_number}/{len(batch_files)} batches",
                flush=True
            )

# Print attack-wise results
print("\n" + "=" * 90)
print("ATTACK-WISE SPOOF DETECTION RESULTS")
print("=" * 90)

print(
    f"{'Attack':<10}"
    f"{'Total':<10}"
    f"{'Detected':<12}"
    f"{'Missed':<10}"
    f"{'Recall %':<12}"
    f"{'Mean Score':<12}"
)

rows = []

for attack_id in sorted(results):

    item = results[attack_id]

    total = item["total"]
    detected = item["detected"]
    missed = item["missed"]

    recall = (detected / total) * 100
    mean_score = np.mean(item["scores"])

    print(
        f"{attack_id:<10}"
        f"{total:<10}"
        f"{detected:<12}"
        f"{missed:<10}"
        f"{recall:<12.2f}"
        f"{mean_score:<12.4f}"
    )

    rows.append({
        "attack_id": attack_id,
        "total": total,
        "detected": detected,
        "missed": missed,
        "recall_percent": recall,
        "mean_score": mean_score
    })

# Save results
output_dir = ROOT / "reports" / "evaluation"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "attack_wise_results.csv"

pd.DataFrame(rows).to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

print("Total spoof processed:", total_spoof_processed)
print("Attack categories analyzed:", len(results))
print("Results saved to:", output_path)

print("\nATTACK-WISE ANALYSIS COMPLETED!")
