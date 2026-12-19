
from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "audio"
    / "asvspoof2019"
    / "LA"
    / "LA"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metadata"
    / "asvspoof2019_la_metadata.csv"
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


def build_metadata():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    missing_files = []

    for split_name, paths in SPLITS.items():

        audio_dir = DATASET_ROOT / paths["audio"]
        protocol_file = DATASET_ROOT / paths["protocol"]

        with open(
            protocol_file,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                columns = line.strip().split()

                if len(columns) != 5:
                    continue

                speaker_id = columns[0]
                audio_id = columns[1]
                system_id = columns[3]
                label = columns[4].lower()

                audio_file = audio_dir / f"{audio_id}.flac"

                if not audio_file.exists():
                    missing_files.append(audio_id)
                    continue

                records.append({
                    "audio_id": audio_id,
                    "speaker_id": speaker_id,
                    "attack_id": system_id,
                    "label": label,
                    "split": split_name,
                    "audio_path": str(audio_file.relative_to(PROJECT_ROOT)),
                    "file_size_bytes": audio_file.stat().st_size
                })

    fieldnames = [
        "audio_id",
        "speaker_id",
        "attack_id",
        "label",
        "split",
        "audio_path",
        "file_size_bytes"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n================================")
    print(" FAKEFINDER AI")
    print(" METADATA GENERATION")
    print("================================")

    print(f"Total records: {len(records)}")
    print(f"Missing audio files: {len(missing_files)}")
    print(f"Output file: {OUTPUT_FILE}")

    for split in SPLITS:
        count = sum(
            1 for record in records
            if record["split"] == split
        )
        print(f"{split.upper()} records: {count}")

    print("\nMetadata generation completed!")


if __name__ == "__main__":
    build_metadata()
