# FakeFinder AI
### Detect the Fake. Discover the Truth.

**AI-Powered Multimodal Deepfake Detection and Media Forensics Platform**

FakeFinder AI is an experimental deepfake detection platform that analyses audio and video media using deep learning models. It provides independent audio and visual assessments and an experimental multimodal fusion result when both modalities are available.

The project focuses on identifying potentially synthetic or manipulated media while communicating model predictions, evaluation results and known limitations transparently.

---

## 1. Project Overview

With the rapid advancement of generative AI, synthetic voices and manipulated videos are becoming increasingly realistic. Detecting such content is an important challenge in digital media security and forensics.

FakeFinder AI addresses this challenge through three analysis modes:

- **Audio Detection:** Identifies potential synthetic speech using WavLM-based audio representations.
- **Video Detection:** Examines extracted facial frames using an EfficientNet-B0 deep learning classifier.
- **Multimodal Detection:** Combines available audio and video model scores using an experimental equal-weight fusion approach.

The system provides an interactive web interface connected to a Python-based API.

## 2. Key Features

### Implemented Features

- Audio deepfake detection using WavLM.
- Video deepfake detection using EfficientNet-B0.
- Independent audio and video prediction results.
- Experimental audio-video score fusion.
- Video-only fallback when audio is unavailable.
- Upload-based media analysis.
- Interactive React dashboard.
- FastAPI backend integration.
- Fake and real score visualisation.
- Basic error handling and analysis status indicators.

### Planned Improvements

- Lip-sync inconsistency detection.
- Temporal analysis across video frames.
- Suspicious timestamp and frame-level explanations.
- Evidence-based risk categorisation.
- Downloadable forensic reports.
- More extensive real-world dataset evaluation.
- Improved cross-domain generalisation.

## 3. System Architecture

```text
                 USER
                   |
                   v
          REACT WEB INTERFACE
                   |
                   v
             FASTAPI BACKEND
                   |
             MEDIA PROCESSING
                   |
          +--------+--------+
          |                 |
          v                 v
     AUDIO BRANCH       VIDEO BRANCH
          |                 |
        WavLM           Face Extraction
          |                 |
     Audio Features     EfficientNet-B0
          |                 |
     Audio Prediction   Video Prediction
          |                 |
          +--------+--------+
                   |
                   v
          EXPERIMENTAL FUSION
                   |
                   v
           FINAL ASSESSMENT
                   |
                   v
           RESULTS DASHBOARD
```

When audio is unavailable, the system can provide a video-only assessment.

## 4. Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Audio Processing | Librosa, NumPy, SciPy |
| Video Processing | OpenCV, MTCNN |
| Audio Model | WavLM Base |
| Video Model | EfficientNet-B0 |
| Deep Learning | PyTorch, Torchvision |
| Backend | FastAPI |
| Frontend | React, Vite |
| UI Components | Lucide React |
| Experimentation | Jupyter Notebook |
| Version Control | Git, GitHub |
| Development Environment | Visual Studio Code |

## 5. Datasets

### Audio Dataset

**ASVspoof 2019 Logical Access (LA)**

- Total recordings: 121,461
- Training recordings: 25,380
- Development recordings: 24,844
- Evaluation recordings: 71,237
- Classes: Bonafide and Spoof

The audio branch uses the WavLM Base pretrained model (`microsoft/wavlm-base`) to generate 768-dimensional audio embeddings.

A classifier is trained on these representations to distinguish genuine and spoofed speech.

### Video Dataset

**DFB DeepFake Detection Cropped Dataset**

- Total video clips: 3,293
- Real clips: 1,727
- Fake clips: 1,566
- Face crops extracted: 23,158

The video branch extracts facial frames and uses an EfficientNet-B0 classifier to identify potential visual manipulation.

**Dataset limitation:** The available video clips used in this experiment contain no audio. Therefore, they cannot independently validate paired audio-video fusion performance.

## 6. Model Methodology

### Audio Detection — WavLM

1. Load the audio file.
2. Convert the audio to mono and resample to 16 kHz.
3. Analyse audio using four-second segments with overlapping windows.
4. Extract embeddings using pretrained WavLM Base.
5. Pass the embeddings through a trained MLP classifier.
6. Aggregate segment-level spoof scores to produce an audio assessment.

### Video Detection — EfficientNet-B0

1. Load the video file.
2. Extract selected video frames.
3. Detect faces using MTCNN.
4. Process suitable facial crops using EfficientNet-B0.
5. Aggregate frame-level predictions.
6. Produce a video-level fake or real assessment.

### Multimodal Detection

When both audio and video are available, the system combines their respective fake scores using experimental equal-weight averaging.

When audio is unavailable, the system falls back to video-only assessment.

The fusion score is experimental and is not an independently calibrated probability.

## 7. Experimental Results

### Audio Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 92.60% |
| Balanced Accuracy | 93.19% |
| Precision | 99.25% |
| Spoof Recall | 92.45% |
| F1 Score | 95.73% |
| ROC-AUC | 98.13% |
| Equal Error Rate | 6.95% |

**Important observation:** Performance varies across spoof attack types. The model has weaker recall for some unseen attack conditions, particularly A19.

### Video Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 95.10% |
| Balanced Accuracy | 95.18% |
| Precision | 93.33% |
| Fake Recall | 96.55% |
| F1 Score | 94.92% |
| ROC-AUC | 99.00% |

Four videos without usable face crops were excluded from the reported test evaluation.

**Important observation:** These results represent evaluation on the available dataset and do not guarantee equivalent performance on arbitrary real-world videos.

## 8. Current Project Status

| Component | Status |
|---|---|
| Environment and repository setup | Completed |
| Audio dataset preprocessing | Completed |
| WavLM audio classifier | Implemented and evaluated |
| Video dataset preprocessing | Completed |
| EfficientNet-B0 video classifier | Implemented and evaluated |
| Multimodal inference pipeline | Implemented |
| FastAPI backend | Implemented and tested |
| React frontend | Implemented and integrated |
| Lip-sync analysis | Planned |
| Forensic report generation | Planned |
| Deployment | Future improvement |

## 9. Known Limitations

FakeFinder AI has several limitations that must be considered when interpreting its predictions.

1. **Domain generalisation:** Performance on benchmark datasets does not necessarily transfer to arbitrary real-world recordings.
2. **Unseen attack patterns:** Some audio spoofing attacks are more difficult to detect than others.
3. **Real-world false positives:** Genuine recordings may occasionally be classified as spoofed.
4. **Video dataset limitations:** The available video dataset does not contain paired audio for multimodal validation.
5. **Experimental fusion:** Equal-weight score averaging has not been independently validated or calibrated.
6. **Limited explainability:** Detailed suspicious timestamps, lip-sync analysis and frame-level forensic explanations are not yet implemented.

## 10. Future Scope

- Train and evaluate on more diverse real-world audio and video datasets.
- Improve detection of unseen synthetic speech attacks.
- Integrate lip-sync and audiovisual consistency analysis.
- Explore more advanced multimodal fusion architectures.
- Add temporal video analysis.
- Introduce explainable AI visualisations.
- Generate downloadable forensic analysis reports.
- Evaluate deployment performance and scalability.

## 11. Responsible AI Disclaimer

FakeFinder AI is an experimental AI-based detection and forensic assistance system.

Its predictions are estimates and must not be treated as definitive proof that a media file is authentic or manipulated. False positives and false negatives are possible.

The results should be interpreted alongside independent verification and other available evidence.

## 12. Author

Developed as an individual academic and portfolio project in Artificial Intelligence, Machine Learning, Deep Learning and Digital Media Forensics.

**Project:** FakeFinder AI  
**Tagline:** Detect the Fake. Discover the Truth.