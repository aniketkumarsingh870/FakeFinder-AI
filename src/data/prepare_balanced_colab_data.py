
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_ROOT = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "colab_transfer" / "balanced"

SEED = 42

def prepare_split(split_name):
    print(f"\nPreparing {split_name.upper()} dataset...")

    input_dir = FEATURE_ROOT / split_name

    feature_files = sorted(
        input_dir.glob(f"X_{split_name}_batch_*.npy")
    )

    if not feature_files:
        raise FileNotFoundError(
            f"No feature batches found in {input_dir}"
        )

    candidates = {}

    # First pass: collect label positions.
    for batch_index, x_file in enumerate(feature_files):
        batch_number = x_file.stem.split("_")[-1]

        y_file = input_dir / f"y_{split_name}_batch_{batch_number}.npy"
        id_file = input_dir / f"ids_{split_name}_batch_{batch_number}.npy"

        if not y_file.exists() or not id_file.exists():
            raise FileNotFoundError(
                f"Missing label or ID file for batch {batch_number}"
            )

        labels = np.load(y_file)

        for row_index, label in enumerate(labels):
            label = label.item()
            candidates.setdefault(label, []).append(
                (batch_index, row_index)
            )

    if len(candidates) != 2:
        raise ValueError(
            f"Expected exactly 2 classes, found: {list(candidates)}"
        )

    class_counts = {
        label: len(positions)
        for label, positions in candidates.items()
    }

    print("Original class counts:", class_counts)

    samples_per_class = min(class_counts.values())

    print("Selected samples per class:", samples_per_class)

    rng = np.random.default_rng(SEED)

    selected = {}

    for label, positions in candidates.items():
        chosen_indices = rng.choice(
            len(positions),
            size=samples_per_class,
            replace=False
        )

        selected[label] = [
            positions[i] for i in chosen_indices
        ]

    # Group selected positions by batch.
    batch_selections = {}

    for label, positions in selected.items():
        for batch_index, row_index in positions:
            batch_selections.setdefault(
                batch_index, []
            ).append((row_index, label))

    X_parts = []
    y_parts = []
    id_parts = []

    # Second pass: load only selected feature rows.
    for batch_index, selections in batch_selections.items():
        x_file = feature_files[batch_index]
        batch_number = x_file.stem.split("_")[-1]

        y_file = input_dir / f"y_{split_name}_batch_{batch_number}.npy"
        id_file = input_dir / f"ids_{split_name}_batch_{batch_number}.npy"

        X_batch = np.load(x_file, mmap_mode="r")
        ids_batch = np.load(id_file)

        indices = [item[0] for item in selections]

        X_parts.append(
            np.asarray(X_batch[indices], dtype=np.float16)
        )

        y_parts.extend(
            [item[1] for item in selections]
        )

        id_parts.extend(
            [str(ids_batch[i]) for i in indices]
        )

        print(f"Collected batch {batch_number}")

    X = np.concatenate(X_parts, axis=0)
    y = np.asarray(y_parts)
    ids = np.asarray(id_parts, dtype=str)

    # Shuffle all selected samples together.
    order = rng.permutation(len(y))

    X = X[order]
    y = y[order]
    ids = ids[order]

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_ROOT / f"{split_name}_balanced.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        ids=ids
    )

    print("\nSaved:", output_file)
    print("Feature shape:", X.shape)
    print("Label counts:", {
        str(label): int(np.sum(y == label))
        for label in np.unique(y)
    })
    print("Data type:", X.dtype)
    print("File size (MB):", round(
        output_file.stat().st_size / (1024 * 1024), 2
    ))


if __name__ == "__main__":
    prepare_split("train")
    prepare_split("dev")

    print("\nBALANCED DATA PREPARATION COMPLETED!")
