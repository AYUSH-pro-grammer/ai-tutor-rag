"""Extraction and chunking, on small PDFs that reproduce the problems found in Sound.pdf."""

import pymupdf
import pytest

from app.chunker import chunk_pages
from app.extract import clean_lines, drop_repeated_pages, extract_pages


def make_pdf(path, pages):
    """pages: a list of [(x, y, text), ...]"""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=576, height=784)
        for x, y, text in items:
            page.insert_text((x, y), text, fontsize=9)
    doc.save(path)
    return path


FILL = "The filler sentence gives the page enough readable text. "


def sentences(n, words=10):
    return " ".join(f"Sentence number {i} " + "word " * (words - 4) + "end." for i in range(n))


def test_left_column_is_read_before_right(tmp_path):
    items = [(320, 100, "right top"), (60, 100, "left top"), (60, 300, "left bottom"), (320, 300, "right bottom")]
    items += [(60, 400 + 12 * i, f"{i} {FILL[:43]}") for i in range(8)]
    text = extract_pages(make_pdf(tmp_path / "a.pdf", [items]))[0]["text"]
    order = [text.index(t) for t in ("left top", "left bottom", "right top", "right bottom")]
    assert order == sorted(order)


def test_headers_go_but_table_numbers_stay(tmp_path):
    def page(n):
        body = [(60, 200 + 12 * i, f"{FILL[:40]} {n}{i}") for i in range(6)]
        return [(60, 30, "SCIENCE"), (300, 770, f"{130 + n}"), (60, 400, "Air"), (200, 400, "346")] + body

    pages = extract_pages(make_pdf(tmp_path / "a.pdf", [page(n) for n in range(3)]))
    assert all("SCIENCE" not in p["text"] for p in pages)
    assert "131" not in pages[1]["text"].split()
    assert "346" in pages[0]["text"]  # a 'drop short numbers' rule would lose this


def test_overprinted_lines_collapse():
    assert clean_lines(["Fig. 1:", "Fig. 1:", "Fig. 1: Low pitch"]) == ["Fig. 1: Low pitch"]
    assert clean_lines(["Air", "346", "346"]) == ["Air", "346", "346"]


def test_repeated_page_is_indexed_once():
    pages = [{"page": 1, "text": "a"}, {"page": 2, "text": "a"}, {"page": 3, "text": ""}, {"page": 4, "text": "b"}]
    assert [p["page"] for p in drop_repeated_pages(pages)] == [1, 4]


def test_scanned_and_damaged_pdfs_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="scanned"):
        extract_pages(make_pdf(tmp_path / "blank.pdf", [[]]))
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.7 not really")
    with pytest.raises(ValueError):
        extract_pages(tmp_path / "bad.pdf")


def test_chunks_have_size_overlap_and_pages():
    chunks = chunk_pages([{"page": 1, "text": sentences(20)}, {"page": 2, "text": sentences(20)}], 50, 10)
    assert len(chunks) > 5
    assert all(len(c["text"].split()) <= 60 for c in chunks)
    assert chunks[0]["text"].split(". ")[-1] in chunks[1]["text"]
    assert chunks[0]["pages"] == [1] and chunks[-1]["pages"] == [2]


def test_no_chunk_is_only_leftover_overlap():
    chunks = chunk_pages([{"page": 1, "text": sentences(5)}], 50, 30)
    assert len(chunks) == 1


def test_very_long_line_is_split():
    chunks = chunk_pages([{"page": 1, "text": "word " * 1000}], 100, 20)
    assert max(len(c["text"].split()) for c in chunks) <= 140


def test_headings_set_the_section_and_units_do_not():
    text = "11.2.3 SPEED OF SOUND IN DIFFERENT\nMEDIA\n\n" + sentences(3) + "\n1.5 km?\n" + sentences(2)
    assert {c["section"] for c in chunk_pages([{"page": 1, "text": text}])} == {"11.2.3 Speed of sound in different media"}


def test_question_lists_are_not_indexed():
    text = f"{sentences(3)}\n\nQuestions\n\n1.\nWhat is an apple?\n\n{sentences(3)}\n\nExercises\n\n1. What is a pear?"
    indexed = " ".join(c["text"] for c in chunk_pages([{"page": 1, "text": text}]))
    assert "apple" not in indexed and "pear" not in indexed
    assert indexed.count("Sentence number 0") == 2  # the text after the question box is kept
