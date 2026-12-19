
import numpy as np
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_DIR = PROJECT_ROOT / "data/processed/features/eval_batches"

files = sorted(BATCH_DIR.glob("eval_batch_*.npz"))

total_samples = 0
label_counts = Counter()
all_ids = set()

print("FAKEFINDER AI - EVALUATION DATA VERIFICATION")
print("=" * 50)

for file in files:
    with np.load(file) as data:
        X = data["X"]
        y = data["y"]
        ids = data["ids"]

        assert X.ndim == 3, f"Invalid dimensions: {file.name}"
        assert X.shape[1:] == (128, 251), f"Invalid shape: {file.name}"
        assert len(X) == len(y) == len(ids), f"Count mismatch: {file.name}"
        assert np.isfinite(X).all(), f"Invalid values: {file.name}"

        total_samples += len(X)
        label_counts.update(y.tolist())

        for audio_id in ids:
            audio_id = str(audio_id)
            assert audio_id not in all_ids, f"Duplicate ID: {audio_id}"
            all_ids.add(audio_id)

print("Total batches:", len(files))
print("Total samples:", total_samples)
print("Label counts:", dict(label_counts))
print("Unique audio IDs:", len(all_ids))

assert len(files) == 143
assert total_samples == 71237
assert label_counts["bonafide"] == 7355
assert label_counts["spoof"] == 63882

print("\nALL EVALUATION FEATURES VERIFIED SUCCESSFULLY!")
