"""Clean pages -> overlapping, sentence-aware chunks that remember their page and section."""

import re

# Split after . ! ? but not after 'Fig.' or an initial such as 'J.C.'
SENTENCE = re.compile(r"(?<!Fig\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9(])")
# '11.2 Propagation of Sound'. The capital letter stops '1.5 km?' from counting as a heading.
HEADING = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s+([A-Z].{2,80})$")
QUESTIONS = re.compile(r"^(Questions|Exercises?)$", re.I)
SUMMARY = re.compile(r"^What you have learnt$", re.I)
NUMBERED = re.compile(r"^\d{1,2}\.(\s|$)")
MIN_WORDS = 15


def _count(text: str) -> int:
    return len(text.split())


def _split_long(sentence: str, limit: int) -> list[str]:
    """Bullet lists and formulas can form one huge 'sentence', so cut those by word count."""
    words = sentence.split()
    return [" ".join(words[i : i + limit]) for i in range(0, len(words), limit)]


def _units(pages, skip_questions):
    """Yield ('heading', title, page) and ('text', paragraph, page) in reading order."""
    in_exercises = in_box = False
    for p in pages:
        lines, para = [], []
        for block in p["text"].split("\n\n"):
            joined = " ".join(block.split("\n"))
            if QUESTIONS.match(block.split("\n")[0]):
                # 'Exercises' runs to the end of the chapter, a 'Questions' box is a few numbered items
                in_exercises = in_exercises or block.lower().startswith("exercise")
                in_box = not in_exercises
                if skip_questions:
                    continue
            elif in_box and not NUMBERED.match(joined):
                in_box = False
            if HEADING.match(block.split("\n")[0]):
                in_exercises = in_box = False
            if skip_questions and (in_exercises or in_box):
                continue
            lines += [joined] if SUMMARY.match(joined) else block.split("\n")

        i = 0
        while i < len(lines):
            heading = HEADING.match(lines[i])
            if heading or SUMMARY.match(lines[i]):
                if para:
                    yield "text", " ".join(para), p["page"]
                    para = []
                title = lines[i]
                if heading and heading[2].isupper():
                    # '11.2.3 SPEED OF SOUND IN DIFFERENT' continues on the next line as 'MEDIA'
                    while i + 1 < len(lines) and re.fullmatch(r"[A-Z][A-Z ]+", lines[i + 1]):
                        i += 1
                        title += " " + lines[i]
                    number, words = title.split(" ", 1)
                    title = f"{number} {words.capitalize()}"
                yield "heading", title, p["page"]
            else:
                para.append(lines[i])
            i += 1
        if para:
            yield "text", " ".join(para), p["page"]


def chunk_pages(pages, target_words=140, overlap_words=30, skip_questions=True) -> list[dict]:
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[tuple[str, int]] = []  # (sentence, page)
    fresh = 0  # sentences in buf that are new, i.e. not carried over as overlap

    def flush(keep_overlap: bool):
        nonlocal buf, fresh
        text = " ".join(s for s, _ in buf)
        # 'fresh' stops a leftover overlap tail from being stored again as its own chunk
        if fresh and _count(text) >= MIN_WORDS:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted({page for _, page in buf}),
                    "section": section,
                }
            )
        tail: list[tuple[str, int]] = []
        if keep_overlap and overlap_words:
            for item in reversed(buf):
                if _count(item[0]) > overlap_words * 2:
                    break  # one very long sentence would turn the overlap into a full copy
                tail.insert(0, item)
                if sum(_count(s) for s, _ in tail) >= overlap_words:
                    break
        buf, fresh = tail, 0

    for kind, value, page in _units(pages, skip_questions):
        if kind == "heading":
            flush(keep_overlap=False)  # sections are separate topics, so no overlap between them
            section = value
            continue
        for sentence in SENTENCE.split(value):
            for part in _split_long(sentence, target_words):
                buf.append((part, page))
                fresh += 1
                if sum(_count(s) for s, _ in buf) >= target_words:
                    flush(keep_overlap=True)
    flush(keep_overlap=False)
    return chunks
