"""PDF file -> searchable index. Used by POST /upload and by the evaluation scripts."""

import numpy as np

from . import config as C
from . import llm
from .chunker import chunk_pages
from .extract import drop_repeated_pages, extract_pages


def build_index(pdf_path, chunk_words=None, overlap_words=None) -> tuple[list[dict], list[dict], np.ndarray]:
    """Return (pages, chunks, vectors). Raises ValueError when the PDF has no usable text."""
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(
        drop_repeated_pages(pages),
        C.CHUNK_WORDS if chunk_words is None else chunk_words,
        C.OVERLAP_WORDS if overlap_words is None else overlap_words,
    )
    if not chunks:
        raise ValueError("The PDF has too little text to answer questions from.")
    return pages, chunks, llm.embed_documents([c["text"] for c in chunks])
