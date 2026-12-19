
import numpy as np
import pandas as pd
import librosa
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT
    / "data/processed/metadata/asvspoof2019_la_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/features/eval_batches"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Audio settings - same as training
SAMPLE_RATE = 16000
DURATION = 4
TARGET_LENGTH = SAMPLE_RATE * DURATION

N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256

BATCH_SIZE = 500

print("=" * 55)
print("FAKEFINDER AI - EVALUATION FEATURE EXTRACTION")
print("=" * 55)

# Read evaluation metadata
df = pd.read_csv(METADATA_PATH)
df = df[df["split"] == "eval"].reset_index(drop=True)

print("Total evaluation records:", len(df))

# Process one audio file
def extract_features(audio_path):

    audio, sr = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    # Pad or truncate to 4 seconds
    if len(audio) < TARGET_LENGTH:
        audio = np.pad(
            audio,
            (0, TARGET_LENGTH - len(audio))
        )
    else:
        audio = audio[:TARGET_LENGTH]

    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db.astype(np.float16)


# Batch extraction
features = []
labels = []
audio_ids = []

total = len(df)
batch_number = 0

for index, row in df.iterrows():

    audio_path = PROJECT_ROOT / row["audio_path"]

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file missing: {audio_path}"
        )

    feature = extract_features(audio_path)

    features.append(feature)
    labels.append(row["label"])
    audio_ids.append(audio_path.stem)

    if len(features) == BATCH_SIZE or index == total - 1:

        batch_number += 1

        X = np.stack(features)
        y = np.asarray(labels)
        ids = np.asarray(audio_ids)

        output_path = (
            OUTPUT_DIR / f"eval_batch_{batch_number:03d}.npz"
        )

        np.savez_compressed(
            output_path,
            X=X,
            y=y,
            ids=ids
        )

        print(
            f"Batch {batch_number} saved | "
            f"Samples: {len(X)} | "
            f"Shape: {X.shape}"
        )

        features.clear()
        labels.clear()
        audio_ids.clear()

print("\n" + "=" * 55)
print("EVALUATION FEATURE EXTRACTION COMPLETED")
print("Total records processed:", total)
print("Total batches:", batch_number)
print("Output directory:", OUTPUT_DIR)
print("=" * 55)
