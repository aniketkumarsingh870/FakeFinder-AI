
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "raw" / "video" / "DFB_Dataset"
OUTPUT_DIR = ROOT / "data" / "processed" / "video" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []

for video in DATASET_DIR.rglob("*.mp4"):
    folder = video.parent.name.lower()

    if folder == "fake":
        label = 1
    elif folder == "real":
        label = 0
    else:
        continue

    records.append({
        "video_id": video.stem,
        "video_path": str(video.resolve()),
        "label": label
    })

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No labelled MP4 files found.")

if df["video_id"].duplicated().any():
    raise RuntimeError("Duplicate video IDs detected.")

# 70% training, 30% temporary
train, temp = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Split remaining 30% equally
val, test = train_test_split(
    temp,
    test_size=0.50,
    random_state=42,
    stratify=temp["label"]
)

for name, data in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    output = OUTPUT_DIR / f"{name}.csv"
    data.to_csv(output, index=False)

    print(f"\n{name.upper()}")
    print("Videos:", len(data))
    print("Real:", int((data.label == 0).sum()))
    print("Fake:", int((data.label == 1).sum()))
    print("Saved:", output)

print("\nTotal videos:", len(df))
print("Video-level split completed successfully.")
