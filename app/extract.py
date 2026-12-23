"""PDF -> clean text, one entry per page, in human reading order.

Sound.pdf is a two-column textbook, so naive extraction goes wrong in several ways: columns
interleave, bold text is printed up to five times, and running headers and page numbers land in
the middle of sentences. Page text is returned as blocks separated by a blank line, so the
chunker can still tell a question box from body text.
"""

import re
from collections import Counter

import pymupdf

MIN_CHARS = 200
BAND_GAP = 20  # points of empty space across the whole page that separate two layouts
GLYPHS = re.compile(r"^(OUND|C ?hapter|Q|[^\w=+×÷]+)$")  # drop-cap leftovers and lone bullets
ACTIVITY = re.compile(r"^Activity\s*_+\s*(\d+\.\d+)$")


def _squash(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def clean_lines(lines: list[str]) -> list[str]:
    """Drop leftover glyphs and collapse overprinted (repeated) lines."""
    out: list[str] = []
    for line in map(_squash, lines):
        if not line or GLYPHS.match(line):
            continue
        line = ACTIVITY.sub(r"Activity \1.", line)
        line = re.sub(r"^uestions?$", "Questions", line)  # the big 'Q' is a separate glyph
        # 'Fig. 11.7:' is printed four times and then followed by 'Fig. 11.7: Low pitch ...'.
        # Numbers are left alone: two equal table values in a row are data, not overprinting.
        if out and not line[0].isdigit() and line.startswith(out[-1]):
            out[-1] = line
        else:
            out.append(line)
    return out


def _segments(page) -> list[dict]:
    """Text blocks as {x0, x1, y0, y1, lines, wide}, split where one block spans two columns."""
    middle = page.rect.width / 2
    out = []
    for block in page.get_text("dict")["blocks"]:
        lines = [(l["bbox"], "".join(s["text"] for s in l["spans"])) for l in block.get("lines", [])]
        lines = [(box, text) for box, text in lines if text.strip()]
        wide = any(box[0] < middle - 20 and box[2] > middle + 20 for box, _ in lines)
        left = [l for l in lines if wide or l[0][0] < middle - 20]
        right = [l for l in lines if l not in left]
        for part in (left, right):
            if part:
                out.append(
                    {
                        "x0": min(b[0] for b, _ in part),
                        "y0": min(b[1] for b, _ in part),
                        "y1": max(b[3] for b, _ in part),
                        "lines": part,
                        "wide": wide,
                        "col": 0 if part is left else 1,
                    }
                )
    return out


def _reading_order(segments: list[dict]) -> list[dict]:
    """Left column then right column. Pages that also hold full-width text are cut into bands."""
    segments = sorted(segments, key=lambda s: (s["y0"], s["x0"]))
    if not any(s["wide"] for s in segments):
        return sorted(segments, key=lambda s: (s["col"], round(s["y0"]), s["x0"]))
    bands, bottom = [], None
    for s in segments:
        if bottom is None or s["y0"] - bottom >= BAND_GAP:
            bands.append([])
        bands[-1].append(s)
        bottom = max(bottom or 0, s["y1"])
    ordered = []
    for band in bands:
        if not any(s["wide"] for s in band):
            band.sort(key=lambda s: (s["col"], round(s["y0"]), s["x0"]))
        ordered += band
    return ordered


def _margin_key(text: str) -> str:
    return re.sub(r"\d+", "#", _squash(text)).lower()


def extract_pages(pdf_path) -> list[dict]:
    """Return [{"page": 1, "text": "..."}, ...]. Raises ValueError if there is nothing to index."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError("The PDF is damaged and could not be opened.") from e
    with doc:
        if doc.needs_pass:
            raise ValueError("The PDF is password-protected. Upload an unlocked copy.")
        layouts = [(page.rect.height, _segments(page)) for page in doc]

    # Running headers and footers = short lines in the top or bottom margin that recur on three or
    # more pages, plus bare page numbers there. Checking the POSITION matters: a plain "drop lines
    # of 1-3 digits" rule also deletes real data such as 'Air 346' in the speed-of-sound table.
    def in_margin(box, height):
        return box[1] < 0.11 * height or box[1] > 0.90 * height

    seen_on = Counter()
    for height, segments in layouts:
        seen_on.update({_margin_key(t) for s in segments for b, t in s["lines"] if in_margin(b, height)})

    pages = []
    for number, (height, segments) in enumerate(layouts, start=1):
        for s in segments:
            s["lines"] = [
                (b, t)
                for b, t in s["lines"]
                if not (in_margin(b, height) and (_margin_key(t) == "#" or seen_on[_margin_key(t)] >= 3))
            ]
        blocks = [clean_lines([t for _, t in s["lines"]]) for s in _reading_order([s for s in segments if s["lines"]])]
        pages.append({"page": number, "text": "\n\n".join("\n".join(b) for b in blocks if b)})

    if sum(len(p["text"]) for p in pages) < MIN_CHARS:
        raise ValueError("No readable text found. This looks like a scanned PDF, and OCR is not supported.")
    return pages


def drop_repeated_pages(pages: list[dict]) -> list[dict]:
    """Sound.pdf contains page 10 twice. Indexing both would waste retrieval slots on copies."""
    seen, out = set(), []
    for p in pages:
        if p["text"] and p["text"] not in seen:
            seen.add(p["text"])
            out.append(p)
    return out
