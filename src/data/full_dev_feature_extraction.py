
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
    / "dev"
)

# Configuration
BATCH_SIZE = 500
RANDOM_SEED = 42


def main():

    print("=" * 50)
    print("          FAKEFINDER AI")
    print("    DEVELOPMENT FEATURE EXTRACTION")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading metadata...")

    df = pd.read_csv(METADATA_PATH)

    # Select only official development records
    dev_df = df[df["split"] == "dev"].copy()

    dev_df = dev_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    total_records = len(dev_df)

    print("\nTotal development recordings:", total_records)

    print("\nClass distribution:")
    print(dev_df["label"].value_counts())

    total_successful = 0
    total_failed = 0

    for start in range(0, total_records, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_records)

        batch_df = dev_df.iloc[start:end]

        features = []
        labels = []
        audio_ids = []

        batch_number = start // BATCH_SIZE + 1

        print(
            f"\nProcessing batch {batch_number}: "
            f"records {start + 1} to {end}"
        )

        for _, row in batch_df.iterrows():

            audio_path = PROJECT_ROOT / row["audio_path"]

            try:

                mel = extract_mel_spectrogram(audio_path)

                if mel.shape != (128, 251):
                    raise ValueError(
                        f"Unexpected shape: {mel.shape}"
                    )

                if not np.isfinite(mel).all():
                    raise ValueError(
                        "NaN or infinite values detected."
                    )

                features.append(mel)
                labels.append(row["label"])
                audio_ids.append(row["audio_id"])

            except Exception as error:

                total_failed += 1

                print(
                    f"Failed: {row['audio_id']} - {error}"
                )

        if features:

            X = np.asarray(features, dtype=np.float32)
            y = np.asarray(labels)
            ids = np.asarray(audio_ids)

            np.save(
                OUTPUT_DIR / f"X_dev_batch_{batch_number:03d}.npy",
                X
            )

            np.save(
                OUTPUT_DIR / f"y_dev_batch_{batch_number:03d}.npy",
                y
            )

            np.save(
                OUTPUT_DIR / f"ids_dev_batch_{batch_number:03d}.npy",
                ids
            )

            total_successful += len(features)

            print("Successful:", len(features))
            print("Feature shape:", X.shape)

    print("\n" + "=" * 50)
    print("       DEVELOPMENT EXTRACTION SUMMARY")
    print("=" * 50)

    print("Total records:", total_records)
    print("Successfully processed:", total_successful)
    print("Failed records:", total_failed)

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nDevelopment feature extraction completed.")


if __name__ == "__main__":
    main()
