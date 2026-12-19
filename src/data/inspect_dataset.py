
from pathlib import Path
from collections import Counter
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "audio"
    / "asvspoof2019" / "LA" / "LA"
)

ASV_PROTOCOL_DIR = (
    DATASET_ROOT / "ASVspoof2019_LA_asv_protocols"
)

SPLITS = {
    "train": {
        "audio": "ASVspoof2019_LA_train/flac",
        "protocol": (
            "ASVspoof2019_LA_cm_protocols/"
            "ASVspoof2019.LA.cm.train.trn.txt"
        )
    },
    "dev": {
        "audio": "ASVspoof2019_LA_dev/flac",
        "protocol": (
            "ASVspoof2019_LA_cm_protocols/"
            "ASVspoof2019.LA.cm.dev.trl.txt"
        )
    },
    "eval": {
        "audio": "ASVspoof2019_LA_eval/flac",
        "protocol": (
            "ASVspoof2019_LA_cm_protocols/"
            "ASVspoof2019.LA.cm.eval.trl.txt"
        )
    }
}


def load_asv_protocol_ids():

    if not ASV_PROTOCOL_DIR.exists():
        raise FileNotFoundError(
            f"ASV protocol directory not found: {ASV_PROTOCOL_DIR}"
        )

    # Match ASV development and evaluation audio IDs.
    pattern = re.compile(r"LA_[DE]_A\d+")

    asv_id_sources = {}

    for protocol_file in ASV_PROTOCOL_DIR.glob("*.txt"):

        content = protocol_file.read_text(
            encoding="utf-8",
            errors="replace"
        )

        found_ids = set(pattern.findall(content))

        for audio_id in found_ids:
            asv_id_sources.setdefault(
                audio_id, protocol_file.name
            )

    return asv_id_sources


def inspect_split(name, paths, asv_id_sources):

    audio_dir = DATASET_ROOT / paths["audio"]
    protocol_file = DATASET_ROOT / paths["protocol"]

    if not audio_dir.exists():
        raise FileNotFoundError(audio_dir)

    if not protocol_file.exists():
        raise FileNotFoundError(protocol_file)

    label_counts = Counter()
    protocol_ids = set()
    missing = []

    with open(protocol_file, "r", encoding="utf-8") as file:

        for line in file:

            columns = line.strip().split()

            if len(columns) != 5:
                continue

            speaker_id = columns[0]
            audio_id = columns[1]
            attack_id = columns[3]
            label = columns[4].lower()

            protocol_ids.add(audio_id)
            label_counts[label] += 1

            audio_file = audio_dir / f"{audio_id}.flac"

            if not audio_file.exists():
                missing.append(audio_id)

    actual_files = list(audio_dir.glob("*.flac"))
    actual_ids = {file.stem for file in actual_files}

    unlisted = sorted(actual_ids - protocol_ids)

    # Check unlisted files against ASV protocols.
    asv_matches = [
        audio_id for audio_id in unlisted
        if audio_id in asv_id_sources
    ]

    not_found_in_asv = [
        audio_id for audio_id in unlisted
        if audio_id not in asv_id_sources
    ]

    print(f"\n========== {name.upper()} ==========")

    print(f"Protocol records: {sum(label_counts.values())}")
    print(f"Bonafide: {label_counts['bonafide']}")
    print(f"Spoof: {label_counts['spoof']}")

    other_labels = sum(
        count for label, count in label_counts.items()
        if label not in ("bonafide", "spoof")
    )

    print(f"Other labels: {other_labels}")
    print(f"Actual audio files: {len(actual_files)}")
    print(f"Missing audio files: {len(missing)}")
    print(f"Unlisted audio files: {len(unlisted)}")

    print(f"Found in ASV protocols: {len(asv_matches)}")
    print(f"Not found in ASV protocols: {len(not_found_in_asv)}")

    if not_found_in_asv:
        print("\nFirst 10 IDs not found in ASV protocols:")
        for audio_id in not_found_in_asv[:10]:
            print(audio_id)

    if asv_matches:
        print("\nFirst 5 ASV matches:")
        for audio_id in asv_matches[:5]:
            print(
                audio_id,
                "->",
                asv_id_sources[audio_id]
            )


def inspect_dataset():

    print("\n================================")
    print("       FAKEFINDER AI")
    print("    DATASET INSPECTION")
    print("================================")

    print("\nReading ASV protocol files...")

    asv_id_sources = load_asv_protocol_ids()

    print(f"Unique ASV audio IDs found: {len(asv_id_sources)}")

    for split_name, paths in SPLITS.items():
        inspect_split(split_name, paths, asv_id_sources)

    print("\n================================")
    print(" ASV VERIFICATION COMPLETED")
    print("================================")


if __name__ == "__main__":
    inspect_dataset()
