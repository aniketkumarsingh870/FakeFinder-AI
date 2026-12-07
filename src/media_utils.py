
from pathlib import Path
import hashlib


SUPPORTED_AUDIO = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a"
}

SUPPORTED_VIDEO = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm"
}


def get_media_type(file_path):
    """Identify whether a file is audio or video."""

    path = Path(file_path)

    if path.suffix.lower() in SUPPORTED_AUDIO:
        return "audio"

    if path.suffix.lower() in SUPPORTED_VIDEO:
        return "video"

    return "unsupported"


def validate_media_file(file_path):
    """Check whether a supported media file exists."""

    path = Path(file_path)

    if not path.exists():
        return False

    if not path.is_file():
        return False

    return get_media_type(path) != "unsupported"


def calculate_sha256(file_path):
    """Calculate SHA-256 hash without loading the whole file into memory."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_media_info(file_path):
    """Return basic forensic information about a media file."""

    path = Path(file_path)

    if not validate_media_file(path):
        raise ValueError("Invalid or unsupported media file.")

    return {
        "file_name": path.name,
        "file_extension": path.suffix.lower(),
        "media_type": get_media_type(path),
        "file_size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path)
    }
