
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

X_PATH = FEATURE_DIR / "X_train_balanced_sample.npy"
Y_PATH = FEATURE_DIR / "y_train_balanced_sample.npy"
IDS_PATH = FEATURE_DIR / "audio_ids_balanced_sample.npy"


def main():

    print("=" * 45)
    print("       FAKEFINDER AI")
    print("       FEATURE VERIFICATION")
    print("=" * 45)

    # Check whether files exist
    required_files = [X_PATH, Y_PATH, IDS_PATH]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # Load saved arrays
    X = np.load(X_PATH)
    y = np.load(Y_PATH)
    ids = np.load(IDS_PATH)

    # Display shapes
    print("\nArray information:")
    print("Features shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Audio IDs shape:", ids.shape)

    print("\nData types:")
    print("Features:", X.dtype)
    print("Labels:", y.dtype)
    print("Audio IDs:", ids.dtype)

    # Check sample counts
    print("\nSample count:")
    print("Feature samples:", len(X))
    print("Label samples:", len(y))
    print("Audio IDs:", len(ids))

    # Check expected dimensions
    print("\nDimension check:")

    if X.shape == (100, 128, 251):
        print("PASS: Feature dimensions are correct.")
    else:
        print("WARNING: Unexpected feature dimensions.")

    # Check matching array lengths
    if len(X) == len(y) == len(ids):
        print("PASS: All arrays have matching sample counts.")
    else:
        print("FAIL: Array sample counts do not match.")

    # Check numerical values
    print("\nNumerical validation:")

    if np.isfinite(X).all():
        print("PASS: No NaN or infinite feature values.")
    else:
        print("FAIL: NaN or infinite values detected.")

    # Check class distribution
    print("\nClass distribution:")
    class_counts = pd.Series(y).value_counts()
    print(class_counts)

    if (
        class_counts.get("bonafide", 0) == 50
        and class_counts.get("spoof", 0) == 50
    ):
        print("PASS: Dataset is balanced.")
    else:
        print("WARNING: Class distribution is not 50-50.")

    # Check duplicate audio IDs
    print("\nAudio ID validation:")

    if len(np.unique(ids)) == len(ids):
        print("PASS: All audio IDs are unique.")
    else:
        print("WARNING: Duplicate audio IDs found.")

    # Final summary
    print("\n" + "=" * 45)
    print("       VERIFICATION COMPLETED")
    print("=" * 45)


if __name__ == "__main__":
    main()
