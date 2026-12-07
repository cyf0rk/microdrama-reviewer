from pathlib import Path

# read at call time (not imported by value) so tests can patch them
UPLOAD_DIR = Path(__file__).resolve().parents[2] / "cache" / "uploads"
MAX_BYTES = 500 * 1024 * 1024
MAX_DURATION_S = 10 * 60
EXTENSIONS = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm", ".m4v": "video/x-m4v"}

RESTART_MESSAGE = "The server restarted, please upload again."
FAILED_MESSAGE = "The review failed. Please try again."
LIMIT_MESSAGE = "The review limit has been reached."
