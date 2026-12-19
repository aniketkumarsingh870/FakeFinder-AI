
from pathlib import Path
from math import gcd
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

from scipy.signal import resample_poly
from transformers import AutoModel, AutoFeatureExtractor


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "data" / "processed" / "metadata"
    / "real_world_audio_manifest.csv"
)

OUTPUT = (
    ROOT / "data" / "processed" / "wavlm_embeddings"
    / "real_world_embeddings.npz"
)

MODEL_NAME = "microsoft/wavlm-base"
SAMPLE_RATE = 16000
MAX_SECONDS = 4
BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != SAMPLE_RATE:
        common = gcd(sr, SAMPLE_RATE)

        audio = resample_poly(
            audio,
            SAMPLE_RATE // common,
            sr // common
        ).astype(np.float32)

    max_samples = SAMPLE_RATE * MAX_SECONDS
    audio = audio[:max_samples]

    if len(audio) == 0:
        raise ValueError(f"Empty audio: {path}")

    return audio


def main():

    print("========== REAL-WORLD WAVLM EXTRACTION ==========")
    print("Device:", DEVICE)

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    df = pd.read_csv(MANIFEST)

    required = {"audio_path", "label", "source"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    df = df.reset_index(drop=True)

    print("Total recordings:", len(df))
    print("\nLabel counts:")
    print(df["label"].value_counts())

    extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    wavlm = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    wavlm.eval()

    all_embeddings = []
    all_labels = []
    all_sources = []
    all_paths = []

    for start in range(0, len(df), BATCH_SIZE):

        batch = df.iloc[start:start + BATCH_SIZE]

        audios = []
        batch_labels = []
        batch_sources = []
        batch_paths = []

        for _, row in batch.iterrows():

            path = Path(str(row["audio_path"]))

            if not path.is_absolute():
                path = ROOT / path

            if not path.exists():
                raise FileNotFoundError(path)

            audio = load_audio(path)
            audios.append(audio)

            label = str(row["label"]).strip().lower()

            if label in ("bonafide", "real"):
                batch_labels.append(0)
            elif label in ("spoof", "fake"):
                batch_labels.append(1)
            else:
                raise ValueError(f"Unknown label: {label}")

            batch_sources.append(str(row["source"]))
            batch_paths.append(str(path))

        inputs = extractor(
            audios,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = wavlm(**inputs)
            hidden = outputs.last_hidden_state

            if "attention_mask" in inputs:

                mask = F.interpolate(
                    inputs["attention_mask"].unsqueeze(1).float(),
                    size=hidden.shape[1],
                    mode="nearest"
                ).squeeze(1)

                pooled = (
                    (hidden * mask.unsqueeze(-1)).sum(dim=1)
                    / mask.sum(dim=1, keepdim=True).clamp(min=1)
                )

            else:
                pooled = hidden.mean(dim=1)

        all_embeddings.append(
            pooled.cpu().numpy().astype(np.float32)
        )

        all_labels.extend(batch_labels)
        all_sources.extend(batch_sources)
        all_paths.extend(batch_paths)

        completed = min(start + BATCH_SIZE, len(df))

        print(
            f"Processed {completed}/{len(df)} recordings"
        )

    X = np.concatenate(all_embeddings, axis=0)
    y = np.asarray(all_labels, dtype=np.int64)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT,
        X=X,
        y=y,
        sources=np.asarray(all_sources),
        audio_paths=np.asarray(all_paths),
        model_name=MODEL_NAME,
        sample_rate=SAMPLE_RATE,
        max_seconds=MAX_SECONDS
    )

    print("\n========== EXTRACTION COMPLETE ==========")
    print("Embedding shape:", X.shape)
    print("Label shape:", y.shape)
    print("Bonafide:", int((y == 0).sum()))
    print("Spoof:", int((y == 1).sum()))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
