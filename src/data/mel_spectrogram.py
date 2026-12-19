
from pathlib import Path

import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from audio_preprocessing import preprocess_audio


# ==========================================
# FAKEFINDER AI - MEL SPECTROGRAM EXTRACTION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256


def extract_mel_spectrogram(audio_path):

    # Step 1: Preprocess audio
    waveform = preprocess_audio(audio_path)

    # Step 2: Generate Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    # Step 3: Convert power to decibels
    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print(" FAKEFINDER AI")
    print(" MEL SPECTROGRAM EXTRACTION")
    print("================================")

    # Load metadata
    metadata_file = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "metadata"
        / "asvspoof2019_la_metadata.csv"
    )

    df = pd.read_csv(metadata_file)

    # Select one bonafide and one spoof sample
    samples = [
        df[df["label"] == "bonafide"].iloc[0],
        df[df["label"] == "spoof"].iloc[0]
    ]

    # Create output directory
    output_dir = (
        PROJECT_ROOT
        / "reports"
        / "spectrograms"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Process both samples
    for sample in samples:

        audio_path = PROJECT_ROOT / sample["audio_path"]

        mel_db = extract_mel_spectrogram(audio_path)

        print("\n--------------------------------")
        print("Audio ID:", sample["audio_id"])
        print("Label:", sample["label"])
        print("Spectrogram shape:", mel_db.shape)
        print("Minimum value:", round(float(mel_db.min()), 2))
        print("Maximum value:", round(float(mel_db.max()), 2))

        # Generate visualization
        plt.figure(figsize=(10, 4))

        librosa.display.specshow(
            mel_db,
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel"
        )

        plt.colorbar(format="%+2.0f dB")

        plt.title(
            f"FakeFinder AI - {sample['label'].upper()} Spectrogram"
        )

        plt.tight_layout()

        # Save image
        output_file = (
            output_dir
            / f"{sample['label']}_spectrogram.png"
        )

        plt.savefig(
            output_file,
            dpi=150
        )

        plt.close()

        print("Saved visualization:", output_file)

    print("\n================================")
    print("Both audio classes processed successfully!")
    print("================================")
