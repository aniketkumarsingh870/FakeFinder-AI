
from pathlib import Path
import argparse
import csv

import cv2
import torch
from PIL import Image
from facenet_pytorch import MTCNN
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data" / "processed" / "video" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "video" / "faces"

FRAMES_PER_VIDEO = 8
IMAGE_SIZE = 224
FACE_MARGIN = 20


def extract_video_faces(video_path, mtcnn, output_folder, video_id):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return []

    frame_indices = [
        int(x) for x in
        __import__("numpy").linspace(
            0, total_frames - 1,
            min(FRAMES_PER_VIDEO, total_frames)
        )
    ]

    frame_indices = sorted(set(frame_indices))
    records = []

    for frame_number in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            with torch.inference_mode():
                boxes, probabilities = mtcnn.detect(frame_rgb)

            if boxes is None:
                continue

            # Select the largest detected face.
            valid_boxes = [
                (box, prob)
                for box, prob in zip(boxes, probabilities)
                if prob is not None and prob >= 0.90
            ]

            if not valid_boxes:
                continue

            box, confidence = max(
                valid_boxes,
                key=lambda item: (
                    (item[0][2] - item[0][0]) *
                    (item[0][3] - item[0][1])
                )
            )

            x1, y1, x2, y2 = map(int, box)

            height, width = frame_rgb.shape[:2]

            x1 = max(0, x1 - FACE_MARGIN)
            y1 = max(0, y1 - FACE_MARGIN)
            x2 = min(width, x2 + FACE_MARGIN)
            y2 = min(height, y2 + FACE_MARGIN)

            if x2 <= x1 or y2 <= y1:
                continue

            face = frame_rgb[y1:y2, x1:x2]

            if face.size == 0:
                continue

            face_image = Image.fromarray(face).resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            filename = f"{video_id}_frame_{frame_number:05d}.jpg"
            save_path = output_folder / filename

            face_image.save(save_path, quality=95)

            records.append({
                "video_id": video_id,
                "frame_number": frame_number,
                "face_path": str(save_path.resolve()),
                "face_confidence": float(confidence)
            })

        except Exception as error:
            print(f"Face detection error in {video_id}: {error}")

    cap.release()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum videos per split. Omit for all videos."
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    mtcnn = MTCNN(
        image_size=IMAGE_SIZE,
        margin=FACE_MARGIN,
        keep_all=True,
        device=device,
        min_face_size=40,
        thresholds=[0.6, 0.7, 0.7]
    )

    total_saved = 0

    for split in ["train", "val", "test"]:

        csv_path = SPLIT_DIR / f"{split}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split file: {csv_path}")

        with open(csv_path, "r", newline="", encoding="utf-8") as file:
            videos = list(csv.DictReader(file))

        if args.limit is not None:
            videos = videos[:args.limit]

        manifest = []

        print(f"\nProcessing {split.upper()}: {len(videos)} videos")

        for video in tqdm(videos, desc=split.upper()):

            video_id = video["video_id"]
            video_path = Path(video["video_path"])
            label = int(video["label"])

            class_name = "fake" if label == 1 else "real"

            output_folder = (
                OUTPUT_DIR / split / class_name
            )
            output_folder.mkdir(parents=True, exist_ok=True)

            face_records = extract_video_faces(
                video_path,
                mtcnn,
                output_folder,
                video_id
            )

            for record in face_records:
                record["label"] = label
                record["split"] = split
                manifest.append(record)

        manifest_path = OUTPUT_DIR / f"{split}_manifest.csv"

        if manifest:
            with open(
                manifest_path, "w",
                newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "video_id",
                        "frame_number",
                        "face_path",
                        "face_confidence",
                        "label",
                        "split"
                    ]
                )
                writer.writeheader()
                writer.writerows(manifest)

        print(f"{split.upper()} face crops:", len(manifest))
        print("Manifest:", manifest_path)

        total_saved += len(manifest)

    print("\n========== FACE EXTRACTION COMPLETE ==========")
    print("Total face images saved:", total_saved)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
