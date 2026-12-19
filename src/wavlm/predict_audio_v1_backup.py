
from pathlib import Path
import sys

import numpy as np
import torch
import soundfile as sf
import torch.nn.functional as F

from scipy.signal import resample_poly
from transformers import AutoModel, AutoFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "wavlm"))

import train_wavlm as training

DEVICE = training.DEVICE
MODEL_PATH = (
    ROOT / "models" / "audio" / "wavlm" /
    "wavlm_best_classifier.pth"
)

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

        print("FakeFinder AI audio detector ready.")

    def predict(self, audio_path):

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        audio, sr = sf.read(
            str(audio_path),
            dtype="float32"
        )

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if sr != 16000:
            from math import gcd
            common = gcd(sr, 16000)

            audio = resample_poly(
                audio,
                16000 // common,
                sr // common
            ).astype(np.float32)

        audio = audio[:16000 * 4]

        if len(audio) == 0:
            raise ValueError("Audio file is empty.")

        inputs = self.extractor(
            [audio],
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
                    inputs["attention_mask"].unsqueeze(1).float(),
                    size=hidden.shape[1],
                    mode="nearest"
                ).squeeze(1)

                embedding = (
                    (hidden * mask.unsqueeze(-1)).sum(dim=1)
                    / mask.sum(dim=1, keepdim=True).clamp(min=1)
                )
            else:
                embedding = hidden.mean(dim=1)

            logit = self.classifier(embedding)
            spoof_probability = torch.sigmoid(logit).item()

        label = (
            "SPOOF"
            if spoof_probability >= 0.5
            else "BONAFIDE"
        )

        return {
            "filename": audio_path.name,
            "prediction": label,
            "spoof_probability": round(spoof_probability * 100, 2),
            "bonafide_probability": round(
                (1 - spoof_probability) * 100, 2
            )
        }


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            'Usage: python src/wavlm/predict_audio.py "path_to_audio.wav"'
        )
        sys.exit(1)

    detector = AudioDetector()
    result = detector.predict(sys.argv[1])

    print("\n========== FAKEFINDER AI ==========")
    for key, value in result.items():
        print(f"{key}: {value}")
