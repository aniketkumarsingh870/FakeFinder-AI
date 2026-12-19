
from pathlib import Path
import sys

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from facenet_pytorch import MTCNN

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "video" / "efficientnet_b0_best.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224
MAX_FRAMES = 8
FACE_CONFIDENCE = 0.90


class VideoDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Video model not found: {MODEL_PATH}"
            )

        print("Loading FakeFinder AI video detector...")

        self.model = models.efficientnet_b0(weights=None)

        in_features = self.model.classifier[1].in_features

        self.model.classifier[1] = torch.nn.Linear(
            in_features, 2
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        # Support common checkpoint formats.
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)

        self.model.to(DEVICE)
        self.model.eval()

        self.mtcnn = MTCNN(
            keep_all=True,
            device=DEVICE
        )

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print("Video detector ready.")
        print("Device:", DEVICE)

    def predict(self, video_path):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            cap.release()
            raise RuntimeError("Video contains no readable frames.")

        frame_count = min(MAX_FRAMES, total_frames)

        frame_indices = [
            int(x)
            for x in torch.linspace(
                0, total_frames - 1, frame_count
            ).tolist()
        ]

        fake_probabilities = []
        processed_frames = 0

        try:

            for frame_index in frame_indices:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_index
                )

                success, frame = cap.read()

                if not success:
                    continue

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(rgb_frame)

                boxes, probabilities = self.mtcnn.detect(
                    pil_image
                )

                if boxes is None or probabilities is None:
                    continue

                valid_faces = []

                for box, confidence in zip(
                    boxes, probabilities
                ):

                    if confidence is None:
                        continue

                    if confidence < FACE_CONFIDENCE:
                        continue

                    x1, y1, x2, y2 = box

                    x1 = max(0, int(x1))
                    y1 = max(0, int(y1))
                    x2 = min(pil_image.width, int(x2))
                    y2 = min(pil_image.height, int(y2))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    area = (x2 - x1) * (y2 - y1)

                    valid_faces.append(
                        (area, (x1, y1, x2, y2))
                    )

                if not valid_faces:
                    continue

                # Select the largest detected face.
                _, largest_box = max(
                    valid_faces,
                    key=lambda item: item[0]
                )

                face = pil_image.crop(largest_box)

                face_tensor = self.transform(face)
                face_tensor = face_tensor.unsqueeze(0).to(DEVICE)

                with torch.inference_mode():

                    logits = self.model(face_tensor)

                    probabilities = F.softmax(
                        logits, dim=1
                    )

                    # Class index 1 represents FAKE.
                    fake_probability = probabilities[
                        0, 1
                    ].item()

                fake_probabilities.append(
                    fake_probability
                )

                processed_frames += 1

        finally:
            cap.release()

        if not fake_probabilities:
            raise RuntimeError(
                "No usable faces detected in the video."
            )

        fake_percentage = (
            sum(fake_probabilities)
            / len(fake_probabilities)
        ) * 100

        real_percentage = 100 - fake_percentage

        prediction = (
            "FAKE"
            if fake_percentage >= 50
            else "REAL"
        )

        result = {
            "filename": video_path.name,
            "prediction": prediction,
            "fake_probability": round(
                fake_percentage, 2
            ),
            "real_probability": round(
                real_percentage, 2
            ),
            "faces_evaluated": processed_frames,
            "frames_sampled": len(frame_indices)
        }

        print("\n========== FAKEFINDER AI VIDEO RESULT ==========")
        print("Filename:", result["filename"])
        print("Prediction:", result["prediction"])
        print(
            "Fake probability:",
            result["fake_probability"], "%"
        )
        print(
            "Real probability:",
            result["real_probability"], "%"
        )
        print(
            "Faces evaluated:",
            result["faces_evaluated"]
        )
        print(
            "Frames sampled:",
            result["frames_sampled"]
        )
        print("================================================")

        return result


# Create a reusable prediction function for multimodal fusion.
_detector = None


def predict_video(video_path):

    global _detector

    if _detector is None:
        _detector = VideoDetector()

    return _detector.predict(video_path)


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            'Usage: python src/video/predict_video.py "video.mp4"'
        )
        sys.exit(1)

    predict_video(sys.argv[1])
