import os
import sys
import tempfile
from pathlib import Path

# Set before app.config is imported: offline fake models and a throwaway data folder.
os.environ.update(FAKE_MODELS="1", DATA_DIR=tempfile.mkdtemp(prefix="ai-tutor-test-"))
os.environ.update(MIN_SIM="0.2", IMG_MIN_SIM="0.3", IMG_HINT_SIM="0.3", IMG_CHAPTER_SIM="0.1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
