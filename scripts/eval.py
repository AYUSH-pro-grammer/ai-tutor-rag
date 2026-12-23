"""Run the golden questions through the whole pipeline (no server needed).

Run: python -m scripts.eval path/to/Sound.pdf [tune|holdout|all] [--show] [--only=word,word]
  gating : refused what it should refuse, answered what it should answer
  answer : the reply contains an expected word and none of the forbidden ones
  image  : the right diagram, or none where none fits
  numbers: every number in the reply also appears in the retrieved text or the question
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from app import config as C
from app import images, ingest, rag

args = [a for a in sys.argv[1:] if not a.startswith("--")]
split = args[1] if len(args) > 1 else "tune"
gold = json.loads((C.ROOT / "tests/golden.json").read_text())
gold = [g for g in gold if split in ("all", g["split"])]
only = next((a.split("=", 1)[1].lower() for a in sys.argv if a.startswith("--only=")), "")
gold = [g for g in gold if any(w in g["q"].lower() for w in only.split(","))]  # --only=flute,echo

_, chunks, vectors = ingest.build_index(args[0])
items = images.load_images()
image_vectors = images.embed_images(items)


def run(g):
    r = rag.answer(g["q"], chunks, vectors, items, image_vectors)
    text = r["answer"].lower()
    if g.get("expect_refusal"):
        gate = words = not r["grounded"]
    elif g.get("expect_words"):
        gate = r["grounded"]
        words = any(w.lower() in text for w in g["expect_words"])
        words = words and all(w.lower() in text for w in g.get("expect_all", []))
    else:
        gate = words = True  # partly covered topic: answering and refusing are both fine
    words = words and not any(w.lower() in text for w in g.get("forbid_words", []))
    image = r["image"]["id"] if r["image"] else None
    invented = rag.numbers(r["answer"]) - rag.numbers(r["context"] + " " + g["q"]) if r["grounded"] else set()
    return g, r, image, gate, words, image in g["expect_image"], not invented


with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(run, gold))

print(f"MIN_SIM={C.MIN_SIM} IMG_MIN_SIM={C.IMG_MIN_SIM} split={split}")
print(f"{'question':58}{'top':>6}  {'outcome':12}{'image':9}{'img score':>9}  failed")
for g, r, image, gate, words, img_ok, num_ok in results:
    outcome = "answered" if r["grounded"] else ("llm refused" if r["llm_called"] else "gate refused")
    failed = [name for name, ok in (("gating", gate), ("answer", words), ("image", img_ok), ("numbers", num_ok)) if not ok]
    print(f"{g['q'][:56]:58}{r['top_score']:6.3f}  {outcome:12}{image or '-':9}{r['image_score']:9.3f}  {', '.join(failed)}")
    if "--show" in sys.argv or failed:
        print("      " + r["answer"].replace("\n", " ")[:420])
n = len(results)
print("\n" + "   ".join(f"{name} {sum(r[i] for r in results)}/{n}" for name, i in (("gating", 3), ("answer", 4), ("image", 5), ("numbers", 6))))
