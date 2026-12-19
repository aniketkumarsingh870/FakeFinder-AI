
from pathlib import Path
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metadata"
    / "asvspoof2019_la_metadata.csv"
)

df = pd.read_csv(CSV_FILE)

print("\n================================")
print(" FAKEFINDER AI")
print(" AUDIO INSPECTION")
print("================================")

# Select one bonafide and one spoof recording
samples = [
    df[df["label"] == "bonafide"].iloc[0],
    df[df["label"] == "spoof"].iloc[0]
]

for sample in samples:

    audio_path = PROJECT_ROOT / sample["audio_path"]

    audio, sample_rate = sf.read(audio_path)

    duration = len(audio) / sample_rate

    print("\n--------------------------------")
    print(f"Audio ID: {sample['audio_id']}")
    print(f"Label: {sample['label']}")
    print(f"Sampling rate: {sample_rate} Hz")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Waveform shape: {audio.shape}")

    if audio.ndim == 1:
        print("Channels: Mono")
    else:
        print(f"Channels: {audio.shape[1]}")

print("\nAudio inspection completed!")
