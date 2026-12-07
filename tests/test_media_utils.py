
import sys
from pathlib import Path

# Allow Python to locate the src folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.media_utils import (
    get_media_type,
    validate_media_file,
    calculate_sha256,
    get_media_info
)


def test_audio_detection():
    assert get_media_type("sample.wav") == "audio"


def test_video_detection():
    assert get_media_type("sample.mp4") == "video"


def test_unsupported_file():
    assert get_media_type("document.pdf") == "unsupported"


def test_invalid_file():
    assert validate_media_file("missing_file.wav") is False


def test_hash_generation():
    test_file = PROJECT_ROOT / "test_sample.wav"
    test_file.write_bytes(b"FakeFinder AI test data")

    try:
        result = calculate_sha256(test_file)
        assert len(result) == 64
    finally:
        test_file.unlink(missing_ok=True)


def test_media_info():
    test_file = PROJECT_ROOT / "test_sample.wav"
    test_file.write_bytes(b"FakeFinder AI test data")

    try:
        info = get_media_info(test_file)

        assert info["file_name"] == "test_sample.wav"
        assert info["media_type"] == "audio"
        assert info["file_size_bytes"] > 0
        assert len(info["sha256"]) == 64
    finally:
        test_file.unlink(missing_ok=True)
