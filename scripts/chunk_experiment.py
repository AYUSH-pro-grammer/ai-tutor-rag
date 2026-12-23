"""Compare chunk sizes on the tuning questions (retrieval only, no chat model).

A question is a hit when one of its top-K chunks contains the 'evidence' phrase from golden.json.
Run: python -m scripts.chunk_experiment path/to/Sound.pdf
"""

import json
import sys

import numpy as np

from app import config as C
from app import llm
from app.chunker import chunk_pages
from app.extract import drop_repeated_pages, extract_pages

pages = extract_pages(sys.argv[1])
gold = [g for g in json.loads((C.ROOT / "tests/golden.json").read_text()) if g["split"] == "tune"]
queries = llm.embed_queries([g["q"] for g in gold])
with_evidence = [i for i, g in enumerate(gold) if g.get("evidence")]


def measure(label, pages, words, overlap=30, skip_questions=True, titles=False):
    chunks = chunk_pages(pages, words, overlap, skip_questions)
    vectors = llm.embed_documents([(f"{c['section']}. " if titles else "") + c["text"] for c in chunks])
    sims = queries @ vectors.T
    ranks = []
    for i in with_evidence:
        texts = [chunks[j]["text"].lower() for j in np.argsort(-sims[i])]
        ranks.append(next((r for r, t in enumerate(texts, 1) if any(e.lower() in t for e in gold[i]["evidence"])), 999))
    best = sims.max(axis=1)
    low = min(b for b, g in zip(best, gold) if g.get("expect_words"))
    high = max(b for b, g in zip(best, gold) if g.get("expect_refusal"))
    n = len(ranks)
    hit = lambda k: f"{sum(r <= k for r in ranks)}/{n}"
    print(f"{label:44}{len(chunks):7}{hit(1):>8}{hit(C.TOP_K):>8}{np.mean([1 / r for r in ranks]):7.2f}{low - high:+8.3f}")


unique = drop_repeated_pages(pages)
print(f"{'setting':44}{'chunks':>7}{'hit@1':>8}{'hit@' + str(C.TOP_K):>8}{'MRR':>7}{'gap':>8}")
for size in (80, 140, 250):
    measure(f"{size} words", unique, size)
measure("140 words, repeated page kept", pages, 140)
measure("140 words, question lists kept", unique, 140, skip_questions=False)
measure("140 words, no overlap", unique, 140, overlap=0)
for size in (80, 140, 250):
    measure(f"{size} words, section title embedded", unique, size, titles=True)
