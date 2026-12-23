"""All settings in one place. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Models (local, free, served by Ollama)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline stand-in, used by the unit tests

# Chunking
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))

# Retrieval. The thresholds were measured with scripts/calibrate.py and scripts/eval.py (see README)
# and only fit this embedding model: re-run both scripts after changing EMBED_MODEL.
TOP_K = int(os.getenv("TOP_K", "4"))
WHOLE_DOC_WORDS = int(os.getenv("WHOLE_DOC_WORDS", "1200"))  # up to this size, send the whole PDF
MIN_SIM = float(os.getenv("MIN_SIM", "0.63"))  # best chunk below this => refuse, model not called
IMG_CHAPTER_SIM = float(os.getenv("IMG_CHAPTER_SIM", "0.70"))  # diagram set below this => other chapter
IMG_HINT_SIM = float(os.getenv("IMG_HINT_SIM", "0.67"))  # diagram matches the question => tell the model
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.72"))  # best final image score below this => no image

# Limits and paths
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
STATIC_DIR = ROOT / "static"
IMAGES_FILE = ROOT / "data" / "images.json"
