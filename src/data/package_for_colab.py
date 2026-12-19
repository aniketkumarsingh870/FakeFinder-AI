
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import math

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_ROOT = PROJECT_ROOT / "data" / "processed" / "features"
METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metadata"
    / "asvspoof2019_la_metadata.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "colab_transfer"

BATCHES_PER_ARCHIVE = 5


def package_split(split, total_batches):

    source_dir = FEATURE_ROOT / split
    output_dir = OUTPUT_DIR / split

    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = "train" if split == "train" else "dev"

    total_archives = math.ceil(
        total_batches / BATCHES_PER_ARCHIVE
    )

    print(f"\nPackaging {split.upper()} features...")

    for archive_number in range(total_archives):

        first = archive_number * BATCHES_PER_ARCHIVE + 1
        last = min(
            first + BATCHES_PER_ARCHIVE - 1,
            total_batches
        )

        archive_path = (
            output_dir
            / f"{split}_part_{archive_number + 1:02d}.zip"
        )

        with ZipFile(
            archive_path,
            "w",
            compression=ZIP_STORED
        ) as archive:

            for batch_number in range(first, last + 1):

                number = f"{batch_number:03d}"

                if split == "train":
                    filenames = [
                        f"X_train_batch_{number}.npy",
                        f"y_train_batch_{number}.npy",
                        f"ids_train_batch_{number}.npy",
                    ]
                else:
                    filenames = [
                        f"X_dev_batch_{number}.npy",
                        f"y_dev_batch_{number}.npy",
                        f"ids_dev_batch_{number}.npy",
                    ]

                for filename in filenames:

                    file_path = source_dir / filename

                    if not file_path.exists():
                        raise FileNotFoundError(
                            f"Missing file: {file_path}"
                        )

                    archive.write(
                        file_path,
                        arcname=f"{split}/{filename}"
                    )

        size_mb = archive_path.stat().st_size / (1024 ** 2)

        print(
            f"Created {archive_path.name} "
            f"({size_mb:.2f} MB)"
        )


def main():

    print("=" * 50)
    print("       FAKEFINDER AI")
    print("       COLAB PACKAGING")
    print("=" * 50)

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata missing: {METADATA_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Package training and development features
    package_split("train", 51)
    package_split("dev", 50)

    # Package metadata separately
    metadata_zip = OUTPUT_DIR / "metadata.zip"

    with ZipFile(
        metadata_zip,
        "w",
        compression=ZIP_STORED
    ) as archive:

        archive.write(
            METADATA_PATH,
            arcname="metadata/asvspoof2019_la_metadata.csv"
        )

    print("\nMetadata archive created.")

    # Display total archive size
    total_bytes = sum(
        file.stat().st_size
        for file in OUTPUT_DIR.rglob("*.zip")
    )

    print("\nTotal ZIP files:", len(
        list(OUTPUT_DIR.rglob("*.zip"))
    ))

    print(
        "Total transfer size:",
        f"{total_bytes / (1024 ** 3):.2f} GB"
    )

    print("\nPackaging completed!")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
