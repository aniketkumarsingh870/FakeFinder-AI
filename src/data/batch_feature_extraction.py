
from pathlib import Path

import numpy as np
import pandas as pd

from mel_spectrogram import extract_mel_spectrogram


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metadata"
    / "asvspoof2019_la_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

# Configuration
MAX_SAMPLES = 100
SAMPLES_PER_CLASS = 50
RANDOM_SEED = 42


def main():

    print("=" * 45)
    print("       FAKEFINDER AI")
    print("   BALANCED FEATURE EXTRACTION")
    print("=" * 45)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load metadata
    print("\nLoading metadata...")

    df = pd.read_csv(METADATA_PATH)

    # Select training records from both classes
    bonafide_df = df[
        (df["split"] == "train") &
        (df["label"] == "bonafide")
    ].sample(
        n=SAMPLES_PER_CLASS,
        random_state=RANDOM_SEED
    )

    spoof_df = df[
        (df["split"] == "train") &
        (df["label"] == "spoof")
    ].sample(
        n=SAMPLES_PER_CLASS,
        random_state=RANDOM_SEED
    )

    # Combine and shuffle the selected records
    train_df = pd.concat(
        [bonafide_df, spoof_df]
    ).sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    print("\nSelected training samples:")
    print(train_df["label"].value_counts())

    # Extract features
    features = []
    labels = []
    audio_ids = []

    print("\nExtracting Mel spectrograms...")

    for index, row in train_df.iterrows():

        audio_path = PROJECT_ROOT / row["audio_path"]

        try:
            mel_spectrogram = extract_mel_spectrogram(audio_path)

            features.append(mel_spectrogram)
            labels.append(row["label"])
            audio_ids.append(row["audio_id"])

            if (index + 1) % 10 == 0:
                print(
                    f"Processed {index + 1}/{MAX_SAMPLES} files"
                )

        except Exception as error:
            print(
                f"Error processing {row['audio_id']}: {error}"
            )

    # Check whether extraction succeeded
    if len(features) == 0:
        print("\nNo features were extracted.")
        return

    # Convert lists into NumPy arrays
    X = np.array(features, dtype=np.float32)
    y = np.array(labels)
    ids = np.array(audio_ids)

    # Save extracted features
    np.save(
        OUTPUT_DIR / "X_train_balanced_sample.npy",
        X
    )

    np.save(
        OUTPUT_DIR / "y_train_balanced_sample.npy",
        y
    )

    np.save(
        OUTPUT_DIR / "audio_ids_balanced_sample.npy",
        ids
    )

    # Display results
    print("\n" + "=" * 45)
    print("       EXTRACTION COMPLETED")
    print("=" * 45)

    print("\nSuccessful files:", len(features))

    print("\nFeature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Audio ID shape:", ids.shape)

    print("\nClass distribution:")
    print(pd.Series(y).value_counts())

    print("\nSaved files:")
    print("X_train_balanced_sample.npy")
    print("y_train_balanced_sample.npy")
    print("audio_ids_balanced_sample.npy")

    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
