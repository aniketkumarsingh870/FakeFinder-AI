
from pathlib import Path
import sys
import subprocess
import tempfile

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src" / "wavlm"))
sys.path.insert(0, str(ROOT / "src" / "video"))

from predict_audio import AudioDetector
from predict_video import predict_video


# --------------------------------------------------
# MULTIMODAL DETECTOR
# --------------------------------------------------

class MultimodalDetector:

    def __init__(self):

        print("\n===================================")
        print(" INITIALIZING FAKEFINDER AI")
        print("===================================")

        self.audio_detector = AudioDetector()

        print("Audio detector: READY")
        print("Video detector: READY")

    # --------------------------------------------------
    # AUDIO EXTRACTION
    # --------------------------------------------------

    def extract_audio(self, video_path, output_path):

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", str(video_path),
            "-map", "0:a:0?",
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output_path)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        # No audio stream or no extracted audio.
        if (
            not output_path.exists()
            or output_path.stat().st_size == 0
        ):
            print("No audio stream found in this video.")
            return False

        if result.returncode != 0:
            raise RuntimeError(
                "Audio extraction failed:\n"
                + result.stderr[-2000:]
            )

        return True

    # --------------------------------------------------
    # MAIN PREDICTION
    # --------------------------------------------------

    def predict(self, video_path):

        video_path = Path(video_path).resolve()

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video file not found: {video_path}"
            )

        print("\n===================================")
        print(" STEP 1: AUDIO ANALYSIS")
        print("===================================")

        audio_result = None

        with tempfile.TemporaryDirectory() as temp_dir:

            audio_path = (
                Path(temp_dir) / "extracted_audio.wav"
            )

            has_audio = self.extract_audio(
                video_path,
                audio_path
            )

            if has_audio:

                print("Audio stream detected.")
                print("Running WavLM audio detector...")

                audio_result = self.audio_detector.predict(
                    audio_path
                )

                if not isinstance(audio_result, dict):
                    raise RuntimeError(
                        "Audio detector returned an invalid result."
                    )

                print("Audio analysis completed.")

            else:

                print("Audio analysis skipped.")

        # --------------------------------------------------
        # VIDEO ANALYSIS
        # --------------------------------------------------

        print("\n===================================")
        print(" STEP 2: VIDEO ANALYSIS")
        print("===================================")

        print("Running EfficientNet-B0 video detector...")

        video_result = predict_video(video_path)

        if not isinstance(video_result, dict):
            raise RuntimeError(
                "Video detector returned an invalid result."
            )

        if "fake_probability" not in video_result:
            raise KeyError(
                "Video result does not contain fake_probability."
            )

        video_fake = (
            float(video_result["fake_probability"]) / 100.0
        )

        if not 0.0 <= video_fake <= 1.0:
            raise ValueError(
                "Invalid video fake probability."
            )

        # --------------------------------------------------
        # FUSION
        # --------------------------------------------------

        if audio_result is not None:

            if "spoof_probability" not in audio_result:
                raise KeyError(
                    "Audio result does not contain spoof_probability."
                )

            audio_fake = (
                float(audio_result["spoof_probability"]) / 100.0
            )

            if not 0.0 <= audio_fake <= 1.0:
                raise ValueError(
                    "Invalid audio spoof probability."
                )

            # Experimental equal-weight fusion.
            combined_fake = (
                audio_fake + video_fake
            ) / 2.0

            fusion_method = (
                "Experimental equal-weight audio-video fusion"
            )

        else:

            audio_fake = None
            combined_fake = video_fake

            fusion_method = (
                "Video-only assessment: audio unavailable"
            )

        combined_real = 1.0 - combined_fake

        final_prediction = (
            "POTENTIAL DEEPFAKE"
            if combined_fake >= 0.5
            else "LIKELY AUTHENTIC"
        )

        # --------------------------------------------------
        # RESULT
        # --------------------------------------------------

        result = {

            "filename": video_path.name,

            "audio_available": audio_result is not None,

            "audio": audio_result,

            "video": video_result,

            "combined_fake_probability": round(
                combined_fake * 100, 2
            ),

            "combined_real_probability": round(
                combined_real * 100, 2
            ),

            "final_prediction": final_prediction,

            "fusion_method": fusion_method
        }

        print("\n===================================")
        print("       FAKEFINDER AI RESULT")
        print("===================================")

        print("\nAUDIO ANALYSIS")

        if audio_result is not None:

            print(
                "Prediction:",
                audio_result.get("prediction", "N/A")
            )

            print(
                "Spoof probability:",
                audio_result["spoof_probability"],
                "%"
            )

            print(
                "Bonafide probability:",
                audio_result.get("bonafide_probability", "N/A"),
                "%"
            )

        else:

            print("Audio unavailable.")
            print("Audio detector was not used.")

        print("\nVIDEO ANALYSIS")

        print(
            "Prediction:",
            video_result.get("prediction", "N/A")
        )

        print(
            "Fake probability:",
            video_result["fake_probability"],
            "%"
        )

        print("\nFINAL ASSESSMENT")

        print("Prediction:", final_prediction)

        print(
            "Combined fake score:",
            result["combined_fake_probability"],
            "%"
        )

        print(
            "Combined real score:",
            result["combined_real_probability"],
            "%"
        )

        print("Fusion method:", fusion_method)

        print("\n===================================")

        return result


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            'Usage: python src/fusion/multimodal_detector.py "video.mp4"'
        )

        sys.exit(1)

    try:

        detector = MultimodalDetector()

        detector.predict(sys.argv[1])

    except Exception as error:

        print("\nFAKEFINDER AI ERROR")
        print("-------------------")
        print(error)

        sys.exit(1)
