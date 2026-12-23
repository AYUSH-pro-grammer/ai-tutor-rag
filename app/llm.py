"""The only file that talks to a model. embed() and chat() wrap a local Ollama server."""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

BATCH = 16  # texts per embedding request
FAKE_DIM = 256


class ModelUnavailable(RuntimeError):
    """Ollama is not running, timed out, or does not have the model. The API returns 503."""


def _post(path: str, payload: dict, timeout: float) -> dict:
    try:
        r = httpx.post(f"{C.OLLAMA_URL}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except httpx.TimeoutException as e:
        raise ModelUnavailable("The local model took too long to answer. Please try again.") from e
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise ModelUnavailable(f"Model not found. Run: ollama pull {payload['model']}") from e
        raise ModelUnavailable("Ollama returned an error. Check the Ollama logs.") from e
    except httpx.HTTPError as e:
        raise ModelUnavailable("Ollama is not running. Start it with: ollama serve") from e


def _fake_embed(text: str) -> np.ndarray:
    """Hash words into buckets. Crude, but deterministic and offline, so tests can use it."""
    v = np.zeros(FAKE_DIM, dtype="float32")
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % FAKE_DIM] += 1.0
    return v


def _embed(texts: list[str]) -> np.ndarray:
    """L2-normalised float32 matrix (n, d). Normalised vectors make a dot product equal cosine."""
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        rows = []
        for i in range(0, len(texts), BATCH):
            payload = {"model": C.EMBED_MODEL, "input": texts[i : i + BATCH]}
            rows += _post("/api/embed", payload, timeout=120)["embeddings"]
        m = np.array(rows, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


# nomic-embed-text is trained with these prefixes. Mixing them up silently hurts retrieval,
# so callers never write them by hand.
def embed_documents(texts: list[str]) -> np.ndarray:
    return _embed([f"search_document: {t}" for t in texts])


def embed_queries(texts: list[str]) -> np.ndarray:
    return _embed([f"search_query: {t}" for t in texts])


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "According to the chapter, [fake-llm] " + user[-200:]
    payload = {
        "model": C.CHAT_MODEL,
        "stream": False,
        "options": {"temperature": 0.2, "seed": 7, "num_ctx": 4096, "num_predict": 400},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    return _post("/api/chat", payload, timeout=180)["message"]["content"].strip()
