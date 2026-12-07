
import sys
import numpy
import pandas
import scipy
import librosa
import soundfile
import cv2
import sklearn
import matplotlib
import torch
import torchvision
import torchaudio

print("=" * 45)
print("       FAKEFINDER AI")
print("       ENVIRONMENT CHECK")
print("=" * 45)

print("Python:", sys.version.split()[0])
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("SciPy:", scipy.__version__)
print("Librosa:", librosa.__version__)
print("OpenCV:", cv2.__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Torchaudio:", torchaudio.__version__)

print("CUDA available:", torch.cuda.is_available())
print("Device: CPU")

print("\nAll core libraries imported successfully!")
print("FakeFinder AI environment is ready.")
