"""Everything known about one uploaded chapter, saved in data/<topicId>/ as JSON and .npy files.

For about 50 chunks a NumPy matrix product is instant, so a vector database would only add setup.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from . import config as C

INDEX_VERSION = "1"  # bump when extraction or chunking changes, so old indexes are rebuilt


class Topic(NamedTuple):
    meta: dict
    chunks: list[dict]
    vectors: np.ndarray
    images: list[dict]
    image_vectors: np.ndarray


def topic_id_for(pdf: bytes) -> str:
    """Same PDF and settings => same id, so a second upload reuses the index instead of rebuilding."""
    settings = f"{INDEX_VERSION}|{C.EMBED_MODEL}|{C.FAKE_MODELS}|{C.CHUNK_WORDS}|{C.OVERLAP_WORDS}|"
    return hashlib.sha256(settings.encode() + C.IMAGES_FILE.read_bytes() + pdf).hexdigest()[:16]


def _folder(topic_id: str):
    if not re.fullmatch(r"[0-9a-f]{16}", topic_id):  # blocks path traversal such as ../../etc
        raise ValueError("Invalid topicId")
    return C.DATA_DIR / topic_id


def save(topic_id: str, topic: Topic) -> None:
    """Write to a temporary folder, then rename, so a half-written index is never visible."""
    target = _folder(topic_id)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="tmp-", dir=C.DATA_DIR)
    try:
        for name in ("meta", "chunks", "images"):
            with open(os.path.join(tmp, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump(getattr(topic, name), f, ensure_ascii=False)
        np.save(os.path.join(tmp, "vectors.npy"), topic.vectors)
        np.save(os.path.join(tmp, "image_vectors.npy"), topic.image_vectors)
        os.rename(tmp, target)
    except OSError:
        if not target.exists():  # it exists when the same PDF was uploaded twice at the same moment
            raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@lru_cache(maxsize=8)
def load(topic_id: str) -> Topic:
    """ValueError for a malformed id, KeyError for an unknown one."""
    folder = _folder(topic_id)
    if not folder.exists():
        raise KeyError(topic_id)
    read = lambda name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return Topic(
        read("meta"), read("chunks"), np.load(folder / "vectors.npy"), read("images"), np.load(folder / "image_vectors.npy")
    )
