
from pathlib import Path
import sys

import numpy as np
import torch
import soundfile as sf
import torch.nn.functional as F

from scipy.signal import resample_poly
from math import gcd
from transformers import AutoModel, AutoFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "wavlm"))

import train_wavlm as training

DEVICE = training.DEVICE

MODEL_PATH = (
    ROOT / "models" / "audio" / "wavlm" /
    "wavlm_best_classifier.pth"
)

# Improved inference configuration
WINDOW_SECONDS = 4
HOP_SECONDS = 2
BATCH_SIZE = 8
THRESHOLD = 0.5


class AudioDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(MODEL_PATH)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        self.classifier = training.WavLMClassifier(
            input_dim=checkpoint["input_dim"]
        ).to(DEVICE)

        self.classifier.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.classifier.eval()

        self.extractor = AutoFeatureExtractor.from_pretrained(
            checkpoint["model_name"]
        )

        self.encoder = AutoModel.from_pretrained(
            checkpoint["model_name"]
        ).to(DEVICE)

        self.encoder.eval()

        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        self.window_samples = WINDOW_SECONDS * 16000
        self.hop_samples = HOP_SECONDS * 16000

        print("FakeFinder AI Audio Detector V2 ready.")
        print("Device:", DEVICE)
        print("Full-duration overlapping analysis: ENABLED")

    def load_audio(self, audio_path):

        audio, sr = sf.read(
            str(audio_path),
            dtype="float32"
        )

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if len(audio) == 0:
            raise ValueError("Audio file is empty.")

        # Replace invalid values
        audio = np.nan_to_num(audio)

        # Resample to 16 kHz
        if sr != 16000:

            common = gcd(sr, 16000)

            audio = resample_poly(
                audio,
                16000 // common,
                sr // common
            ).astype(np.float32)

        return audio

    def create_segments(self, audio):

        total_samples = len(audio)

        if total_samples <= self.window_samples:
            return [audio]

        segments = []

        last_start = total_samples - self.window_samples

        starts = list(
            range(
                0,
                last_start + 1,
                self.hop_samples
            )
        )

        # Ensure the end of the recording is covered
        if starts[-1] != last_start:
            starts.append(last_start)

        for start in starts:

            end = min(
                start + self.window_samples,
                total_samples
            )

            segments.append(audio[start:end])

        return segments

    def predict_batch(self, segments):

        inputs = self.extractor(
            segments,
            sampling_rate=16000,
            padding=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.encoder(**inputs)
            hidden = outputs.last_hidden_state

            if "attention_mask" in inputs:

                mask = F.interpolate(
                    inputs["attention_mask"]
                    .unsqueeze(1)
                    .float(),
                    size=hidden.shape[1],
                    mode="nearest"
                ).squeeze(1)

                embedding = (
                    (hidden * mask.unsqueeze(-1)).sum(dim=1)
                    / mask.sum(dim=1, keepdim=True).clamp(min=1)
                )

            else:
                embedding = hidden.mean(dim=1)

            logits = self.classifier(embedding)

            probabilities = torch.sigmoid(
                logits.reshape(-1)
            )

        return probabilities.cpu().numpy().tolist()

    def predict(self, audio_path):

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        audio = self.load_audio(audio_path)

        duration = len(audio) / 16000

        segments = self.create_segments(audio)

        segment_scores = []

        # Process segments in batches to control GPU memory
        for i in range(0, len(segments), BATCH_SIZE):

            batch = segments[i:i + BATCH_SIZE]

            scores = self.predict_batch(batch)

            segment_scores.extend(scores)

        scores = np.array(segment_scores)

        # Recording-level aggregation
        average_score = float(np.mean(scores))
        highest_score = float(np.max(scores))
        lowest_score = float(np.min(scores))

        prediction = (
            "SPOOF"
            if average_score >= THRESHOLD
            else "BONAFIDE"
        )

        return {

            "filename": audio_path.name,

            "duration_seconds": round(duration, 2),

            "segments_analysed": len(segments),

            "prediction": prediction,

            "spoof_probability": round(
                average_score * 100, 2
            ),

            "bonafide_probability": round(
                (1 - average_score) * 100, 2
            ),

            "highest_segment_spoof_score": round(
                highest_score * 100, 2
            ),

            "lowest_segment_spoof_score": round(
                lowest_score * 100, 2
            ),

            "segment_spoof_scores": [
                round(score * 100, 2)
                for score in scores
            ],

            "aggregation_method": "Mean segment probability"
        }


if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            'Usage: python src/wavlm/predict_audio.py "path_to_audio.wav"'
        )

        sys.exit(1)

    try:

        detector = AudioDetector()

        result = detector.predict(sys.argv[1])

        print("\n========== FAKEFINDER AI V2 ==========")

        for key, value in result.items():
            print(f"{key}: {value}")

    except Exception as error:

        print("\nAUDIO DETECTION ERROR:")
        print(error)

        sys.exit(1)
