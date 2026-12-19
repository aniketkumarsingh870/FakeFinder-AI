
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
    / "train"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metadata"
    / "asvspoof2019_la_metadata.csv"
)

EXPECTED_BATCHES = 51
EXPECTED_RECORDS = 25380
EXPECTED_FEATURE_SHAPE = (128, 251)


def main():

    print("=" * 55)
    print("             FAKEFINDER AI")
    print("       FULL FEATURE VERIFICATION")
    print("=" * 55)

    metadata = pd.read_csv(METADATA_PATH)

    expected_ids = set(
        metadata.loc[
            metadata["split"] == "train",
            "audio_id"
        ].astype(str)
    )

    all_ids = []
    label_counts = Counter()

    total_samples = 0
    total_batches = 0
    failed_batches = []
    invalid_batches = []

    print("\nChecking all batch files...\n")

    for batch_number in range(1, EXPECTED_BATCHES + 1):

        batch_name = f"{batch_number:03d}"

        X_path = FEATURE_DIR / f"X_train_batch_{batch_name}.npy"
        y_path = FEATURE_DIR / f"y_train_batch_{batch_name}.npy"
        ids_path = FEATURE_DIR / f"ids_train_batch_{batch_name}.npy"

        if not all(
            path.exists()
            for path in [X_path, y_path, ids_path]
        ):
            print(f"MISSING FILES: Batch {batch_name}")
            failed_batches.append(batch_name)
            continue

        try:

            X = np.load(X_path)
            y = np.load(y_path)
            ids = np.load(ids_path)

            if not (
                len(X) == len(y) == len(ids)
            ):
                raise ValueError("Array lengths do not match.")

            if X.ndim != 3 or X.shape[1:] != EXPECTED_FEATURE_SHAPE:
                raise ValueError(
                    f"Unexpected feature shape: {X.shape}"
                )

            if not np.isfinite(X).all():
                raise ValueError(
                    "NaN or infinite values found."
                )

            batch_ids = ids.astype(str).tolist()

            all_ids.extend(batch_ids)
            label_counts.update(y.astype(str).tolist())

            total_samples += len(X)
            total_batches += 1

            print(
                f"Batch {batch_name}: PASS "
                f"({len(X)} samples)"
            )

        except Exception as error:

            print(
                f"INVALID BATCH {batch_name}: {error}"
            )

            invalid_batches.append(batch_name)

    # Final dataset checks
    unique_ids = set(all_ids)
    duplicate_count = len(all_ids) - len(unique_ids)

    missing_ids = expected_ids - unique_ids
    unexpected_ids = unique_ids - expected_ids

    print("\n" + "=" * 55)
    print("               FINAL REPORT")
    print("=" * 55)

    print("\nBatches verified:", total_batches)
    print("Expected batches:", EXPECTED_BATCHES)

    print("\nTotal feature samples:", total_samples)
    print("Expected training records:", EXPECTED_RECORDS)

    print("\nClass distribution:")
    print("Bonafide:", label_counts["bonafide"])
    print("Spoof:", label_counts["spoof"])

    print("\nUnique audio IDs:", len(unique_ids))
    print("Duplicate IDs:", duplicate_count)

    print("\nMissing training IDs:", len(missing_ids))
    print("Unexpected IDs:", len(unexpected_ids))

    print("\nMissing batches:", failed_batches)
    print("Invalid batches:", invalid_batches)

    checks = {
        "All batches present": total_batches == EXPECTED_BATCHES,
        "Correct total sample count": total_samples == EXPECTED_RECORDS,
        "No duplicate audio IDs": duplicate_count == 0,
        "All training IDs represented": len(missing_ids) == 0,
        "No unexpected IDs": len(unexpected_ids) == 0,
        "No invalid batches": len(invalid_batches) == 0,
        "No missing batches": len(failed_batches) == 0,
    }

    print("\nVerification checks:")

    for check, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'}: {check}"
        )

    if all(checks.values()):
        print("\nSUCCESS: Full training features verified!")
    else:
        print("\nWARNING: Some verification checks failed.")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
