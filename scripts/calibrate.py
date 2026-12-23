"""Pick MIN_SIM: compare the best chunk score of in-scope and out-of-scope questions.

Run: python -m scripts.calibrate path/to/Sound.pdf
"""

import json
import sys

from app import config as C
from app import ingest, llm

_, chunks, vectors = ingest.build_index(sys.argv[1])
gold = [g for g in json.loads((C.ROOT / "tests/golden.json").read_text()) if g["split"] == "tune"]
scores = (llm.embed_queries([g["q"] for g in gold]) @ vectors.T).max(axis=1)

# 'Speed of light' is only partly covered by the chapter, so it does not count for either side.
inside = sorted((s, g["q"]) for s, g in zip(scores, gold) if g.get("expect_words"))
outside = sorted(((s, g["q"]) for s, g in zip(scores, gold) if g.get("expect_refusal")), reverse=True)

print("in scope, lowest first:")
for s, q in inside:
    print(f"  {s:.3f}  {q}")
print("out of scope, highest first:")
for s, q in outside:
    print(f"  {s:.3f}  {q}")
low, high = inside[0][0], outside[0][0]
print(f"\ngap: lowest in-scope {low:.3f} vs highest out-of-scope {high:.3f}")
print(f"suggested MIN_SIM: {(low + high) / 2:.2f}" if low > high else "the groups overlap: improve retrieval first")
