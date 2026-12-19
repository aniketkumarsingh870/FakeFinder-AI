
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from train_real_world import AudioClassifier

ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS = ROOT / "data/processed/wavlm_embeddings/real_world_embeddings.npz"
CHECKPOINT = ROOT / "models/audio/wavlm/wavlm_real_world_experimental.pth"
MANIFEST = ROOT / "data/processed/metadata/real_world_audio_manifest.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = np.load(EMBEDDINGS)

X = torch.tensor(data["X"], dtype=torch.float32)
paths = data["audio_paths"]

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model = AudioClassifier().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

with torch.inference_mode():
    probabilities = torch.sigmoid(
        model(X.to(DEVICE))
    ).cpu().numpy()

df = pd.read_csv(MANIFEST)

df["audio_path"] = df["audio_path"].apply(
    lambda p: str(Path(p).resolve())
)

path_map = {
    str(Path(p).resolve()): i
    for i, p in enumerate(paths)
}

df["spoof_probability"] = [
    float(probabilities[path_map[p]])
    for p in df["audio_path"]
]

df["predicted_label"] = np.where(
    df["spoof_probability"] >= 0.5,
    "spoof",
    "bonafide"
)

print("\n========== SOURCE-WISE PROBABILITIES ==========")

print(
    df.groupby(["source", "label"])["spoof_probability"]
    .agg(["count", "mean", "median", "min", "max", "std"])
    .round(4)
)

print("\n========== LIVE RECORDINGS ==========")

live = df[df["source"].isin(["live_real", "live_fake"])]

print(
    live.groupby("label")["spoof_probability"]
    .describe()
    .round(4)
)

output = ROOT / "reports/wavlm/real_world"

output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "real_world_all_predictions.csv",
    index=False
)

print("\nSaved detailed predictions.")
