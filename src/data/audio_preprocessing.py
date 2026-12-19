
from pathlib import Path
import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGET_SAMPLE_RATE = 16000
TARGET_DURATION = 4

def preprocess_audio(audio_path):

    waveform, sample_rate = librosa.load(
        audio_path,
        sr=TARGET_SAMPLE_RATE,
        mono=True
    )

    target_length = TARGET_SAMPLE_RATE * TARGET_DURATION

    # Pad shorter recordings
    if len(waveform) < target_length:
        waveform = np.pad(
            waveform,
            (0, target_length - len(waveform))
        )

    # Crop longer recordings
    else:
        waveform = waveform[:target_length]

    return waveform


if __name__ == "__main__":

    sample_file = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "audio"
        / "asvspoof2019"
        / "LA"
        / "LA"
        / "ASVspoof2019_LA_train"
        / "flac"
        / "LA_T_1138215.flac"
    )

    processed_audio = preprocess_audio(sample_file)

    print("\n================================")
    print(" FAKEFINDER AI")
    print(" AUDIO PREPROCESSING")
    print("================================")

    print("Output shape:", processed_audio.shape)
    print("Sample rate:", TARGET_SAMPLE_RATE)
    print("Duration:", len(processed_audio) / TARGET_SAMPLE_RATE)
    print("Data type:", processed_audio.dtype)

    print("\nPreprocessing completed!")
