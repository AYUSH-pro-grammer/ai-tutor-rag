"""Diagram metadata, its embeddings, and choosing at most one diagram per answer."""

import json

import numpy as np

from . import config as C
from . import llm


def load_images(path=None) -> list[dict]:
    items = json.loads((path or C.IMAGES_FILE).read_text(encoding="utf-8"))
    for it in items:
        if not (C.STATIC_DIR / "images" / it["filename"]).exists():
            raise FileNotFoundError(f"images.json lists a missing file: {it['filename']}")
    return items


def with_url(item: dict) -> dict:
    return {**item, "url": f"/static/images/{item['filename']}"}


def embed_images(items: list[dict]) -> np.ndarray:
    """We embed the words that describe a diagram, not its pixels."""
    return llm.embed_documents([f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items])


def images_for_chapter(items: list[dict], vectors: np.ndarray, chunk_vectors: np.ndarray):
    """All diagrams if the set fits this chapter, otherwise none.

    images.json holds one topic's diagrams, so they are judged together. Judged one by one, a
    chapter about light would keep our sound-reflection diagram.
    """
    best_match = (vectors @ chunk_vectors.T).max(axis=1)
    if best_match.mean() >= C.IMG_CHAPTER_SIM:
        return items, vectors
    return [], vectors[:0]


def hint_for(question: str, items: list[dict], vectors: np.ndarray) -> dict | None:
    """The diagram that clearly matches the question itself. Its description joins the context."""
    if not items:
        return None
    sims = vectors @ llm.embed_queries([question])[0]
    best = int(np.argmax(sims))
    return items[best] if sims[best] >= C.IMG_HINT_SIM else None


def score_images(question: str, answer: str, items: list[dict], vectors: np.ndarray) -> np.ndarray:
    """0.6 * sim(question) + 0.4 * sim(answer) + 0.03 per keyword found in the question.

    Keywords are not counted in the answer: 'What is frequency?' is answered with the word
    'compressions', and that alone used to pull in the compression diagram.
    """
    q, a = llm.embed_queries([question, answer[:500]])
    bonus = [0.03 * sum(k.lower() in question.lower() for k in it["keywords"]) for it in items]
    return 0.6 * (vectors @ q) + 0.4 * (vectors @ a) + np.array(bonus, dtype="float32")


def pick_image(question: str, answer: str, items: list[dict], vectors: np.ndarray) -> tuple[dict | None, float]:
    """The best diagram, or None if even the best one is not a confident match. Also its score."""
    if not items:
        return None, 0.0
    scores = score_images(question, answer, items, vectors)
    best = int(np.argmax(scores))
    score = round(float(scores[best]), 3)
    if score < C.IMG_MIN_SIM:
        return None, score  # a wrong picture is worse than no picture
    return {**with_url(items[best]), "score": score}, score
