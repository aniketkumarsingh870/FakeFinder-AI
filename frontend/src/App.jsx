
import { useState } from "react";
import {
  ShieldCheck, AudioLines, Video, ScanSearch,
  Upload, FileAudio, FileVideo, Loader2,
  CheckCircle2, AlertTriangle, Activity,
  FileCheck2, Info, RotateCcw
} from "lucide-react";
import "./App.css";

const API = "http://127.0.0.1:8000";

function formatPercent(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(2)}%` : "N/A";
}

function getStatusClass(prediction = "") {
  const value = prediction.toUpperCase();

  if (value.includes("REAL") || value.includes("BONAFIDE")) {
    return "real";
  }

  if (value.includes("FAKE") || value.includes("SPOOF")) {
    return "fake";
  }

  return "warning";
}

function Score({ label, value }) {
  const number = Number(value);
  const valid = Number.isFinite(number);
  const safeValue = valid ? Math.max(0, Math.min(100, number)) : 0;

  return (
    <div className="score">
      <div className="score-heading">
        <span>{label}</span>
        <strong>{formatPercent(value)}</strong>
      </div>
      <div className="bar">
        <div style={{ width: `${safeValue}%` }} />
      </div>
    </div>
  );
}

function Prediction({ title, data, fakeKey, realKey, icon: Icon }) {
  if (!data) {
    return (
      <div className="result-card unavailable">
        <h3>{title}</h3>
        <p>Analysis data unavailable for this component.</p>
      </div>
    );
  }

  const prediction = data.prediction || "Unavailable";

  return (
    <div className="result-card">
      <div className="result-card-heading">
        <div className="result-card-icon">
          <Icon size={21} />
        </div>
        <h3>{title}</h3>
      </div>

      <div className={`prediction ${getStatusClass(prediction)}`}>
        <span className="prediction-label">MODEL PREDICTION</span>
        <strong>{prediction}</strong>
      </div>

      <Score label="Fake / Spoof score" value={data[fakeKey]} />
      <Score label="Real / Bonafide score" value={data[realKey]} />
    </div>
  );
}

function App() {
  const [mode, setMode] = useState("multimodal");
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const modes = [
    { id: "audio", name: "Audio Detection", icon: AudioLines },
    { id: "video", name: "Video Detection", icon: Video },
    { id: "multimodal", name: "Multimodal", icon: ScanSearch }
  ];

  const handleFile = (selected) => {
    if (!selected) return;

    const ext = selected.name.split(".").pop().toLowerCase();

    const audioExtensions = ["wav", "mp3", "flac", "ogg", "m4a"];
    const videoExtensions = ["mp4", "mov", "avi", "mkv", "webm"];

    const valid = mode === "audio"
      ? audioExtensions.includes(ext)
      : videoExtensions.includes(ext);

    if (!valid) {
      setError(
        mode === "audio"
          ? "Unsupported audio format. Choose WAV, MP3, FLAC, OGG or M4A."
          : "Unsupported video format. Choose MP4, MOV, AVI, MKV or WEBM."
      );
      setFile(null);
      setResult(null);
      return;
    }

    setFile(selected);
    setResult(null);
    setError("");
  };

  const analyse = async () => {
    if (!file) {
      setError("Please select a media file first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const form = new FormData();
      form.append("file", file);

      const response = await fetch(`${API}/analyze/${mode}`, {
        method: "POST",
        body: form
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "The server could not analyse this file."
        );
      }

      if (!data.result) {
        throw new Error("The backend returned an unexpected result.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message || "Unable to connect to the backend. Check that the server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetAnalysis = () => {
    setFile(null);
    setResult(null);
    setError("");
  };

  const output = result?.result;
  const isMultimodal = mode === "multimodal";

  const finalPrediction = output?.final_prediction || "Assessment unavailable";
  const finalClass = getStatusClass(finalPrediction);

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck />
          </div>
          <span>FakeFinder <b>AI</b></span>
        </div>

        <div className="status">
          <span />
          Detection System
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="eyebrow">
            <Activity size={15} />
            AI-POWERED MEDIA FORENSICS
          </div>

          <h1>
            Detect the Fake.
            <br />
            <span>Discover the Truth.</span>
          </h1>

          <p>
            Analyse audio and video media using deep learning models
            to identify potential synthetic or manipulated content.
          </p>

          <div className="hero-features">
            <span><AudioLines size={16} /> WavLM Audio AI</span>
            <span><Video size={16} /> EfficientNet Video AI</span>
            <span><ScanSearch size={16} /> Multimodal Analysis</span>
          </div>
        </section>

        <section className="workspace">
          <div className="section-heading">
            <div>
              <h2>Media Analysis</h2>
              <p>Select an analysis mode to get started.</p>
            </div>

            <span className="secure">
              <ShieldCheck size={15} />
              AI Analysis
            </span>
          </div>

          <div className="mode-grid">
            {modes.map((item) => {
              const Icon = item.icon;

              return (
                <button
                  key={item.id}
                  className={`mode ${mode === item.id ? "active" : ""}`}
                  disabled={loading}
                  onClick={() => {
                    setMode(item.id);
                    resetAnalysis();
                  }}
                >
                  <Icon size={23} />
                  <span>{item.name}</span>
                  {mode === item.id && <CheckCircle2 size={17} />}
                </button>
              );
            })}
          </div>

          <label className="upload-area">
            <input
              type="file"
              hidden
              disabled={loading}
              accept={
                mode === "audio"
                  ? ".wav,.mp3,.flac,.ogg,.m4a"
                  : ".mp4,.mov,.avi,.mkv,.webm"
              }
              onChange={(e) => handleFile(e.target.files?.[0])}
            />

            <div className="upload-icon">
              {mode === "audio" ? <FileAudio /> : <FileVideo />}
            </div>

            <h3>{file ? file.name : "Upload your media file"}</h3>

            <p>
              {file
                ? `${(file.size / (1024 * 1024)).toFixed(2)} MB · Ready for analysis`
                : mode === "audio"
                  ? "Choose an audio file (WAV, MP3, FLAC)"
                  : "Choose a video file (MP4, MOV, AVI, MKV)"}
            </p>

            <span className="browse">
              Browse Files <Upload size={15} />
            </span>
          </label>

          {file && (
            <div className="selected-file">
              <FileCheck2 size={18} />
              <div>
                <strong>File selected</strong>
                <span>{file.name}</span>
              </div>
              <button
                className="remove-file"
                onClick={resetAnalysis}
                disabled={loading}
                aria-label="Remove selected file"
              >
                <RotateCcw size={17} />
              </button>
            </div>
          )}

          {error && (
            <div className="error">
              <AlertTriangle size={18} />
              {error}
            </div>
          )}

          <button
            className="analyse-button"
            disabled={!file || loading}
            onClick={analyse}
          >
            {loading ? (
              <>
                <Loader2 className="spin" />
                Analysing media...
              </>
            ) : (
              <>
                <ScanSearch />
                Start Deepfake Analysis
              </>
            )}
          </button>

          {loading && (
            <p className="loading-text">
              Please wait. AI models are processing your media.
            </p>
          )}
        </section>

        {result && output && (
          <section className="results">
            <div className="section-heading">
              <div>
                <h2>Analysis Results</h2>
                <p>File: {output.filename || file?.name || "Uploaded media"}</p>
              </div>

              <span className="success">
                <CheckCircle2 size={16} />
                Completed
              </span>
            </div>

            {isMultimodal ? (
              <>
                <div className={`final-result ${finalClass}`}>
                  <div className="final-result-top">
                    <span>FINAL ASSESSMENT</span>
                    <ShieldCheck size={25} />
                  </div>

                  <h2>{finalPrediction}</h2>

                  <p>Combined fake / spoof score</p>

                  <strong className="final-score">
                    {formatPercent(output.combined_fake_probability)}
                  </strong>

                  <div className="combined-scores">
                    <div>
                      <span>Fake score</span>
                      <strong>{formatPercent(output.combined_fake_probability)}</strong>
                    </div>
                    <div>
                      <span>Real score</span>
                      <strong>{formatPercent(output.combined_real_probability)}</strong>
                    </div>
                  </div>
                </div>

                <div className="result-grid">
                  <Prediction
                    title="Audio Analysis · WavLM"
                    data={output.audio}
                    fakeKey="spoof_probability"
                    realKey="bonafide_probability"
                    icon={AudioLines}
                  />

                  <Prediction
                    title="Video Analysis · EfficientNet-B0"
                    data={output.video}
                    fakeKey="fake_probability"
                    realKey="real_probability"
                    icon={Video}
                  />
                </div>

                <div className="method">
                  <Info size={17} />
                  <div>
                    <strong>Fusion methodology</strong>
                    <p>
                      {output.fusion_method || "Fusion information unavailable."}
                    </p>
                  </div>
                </div>
              </>
            ) : (
              <Prediction
                title={
                  mode === "audio"
                    ? "Audio Analysis · WavLM"
                    : "Video Analysis · EfficientNet-B0"
                }
                data={output}
                fakeKey={
                  mode === "audio"
                    ? "spoof_probability"
                    : "fake_probability"
                }
                realKey={
                  mode === "audio"
                    ? "bonafide_probability"
                    : "real_probability"
                }
                icon={mode === "audio" ? AudioLines : Video}
              />
            )}

            <div className="disclaimer">
              <AlertTriangle size={19} />
              <p>
                <strong>Important:</strong> AI predictions are estimates,
                not definitive proof of manipulation. False positives and
                false negatives are possible. Multimodal fusion is experimental
                and its combined score is not independently calibrated.
              </p>
            </div>

            <button className="new-analysis" onClick={resetAnalysis}>
              <RotateCcw size={17} />
              Analyse Another File
            </button>
          </section>
        )}
      </main>

      <footer>
        <ShieldCheck size={17} />
        FakeFinder AI · Detect the Fake. Discover the Truth.
      </footer>
    </div>
  );
}

export default App;
