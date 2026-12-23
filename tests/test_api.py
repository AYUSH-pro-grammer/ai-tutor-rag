"""Every endpoint and error code, with fake models (no Ollama needed)."""

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import config, llm, main, rag, store

client = TestClient(main.app)
TEXT = [
    "Sound is produced by vibration. A school bell vibrates when a hammer strikes it.",
    "The human voice is produced by the vocal cords when air from the lungs passes between them.",
    "A stretched rubber band vibrates when you pluck it, and the band makes a sound.",
    "The strings of a sitar and the membrane of a drum vibrate in these musical instruments.",
    "A tuning fork creates a compression with high pressure and a rarefaction with low pressure.",
    "An echo is a reflection of sound. The angle of incidence equals the angle of reflection.",
]


def pdf_bytes(lines):
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((40, 100 + 14 * i), line, fontsize=8)
    return doc.tobytes()


SOUND = pdf_bytes(TEXT)


def upload(data, name="chapter.pdf"):
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


@pytest.fixture
def topic():
    return upload(SOUND).json()["topicId"]


def ask(topic_id, question):
    return client.post("/chat", json={"topicId": topic_id, "question": question})


def test_upload_returns_topic():
    r = upload(SOUND)
    assert r.status_code == 200
    assert r.json()["pages"] == 1 and r.json()["chunks"] >= 1 and r.json()["images"] == 6


def test_same_pdf_reuses_topic_and_other_pdf_does_not(topic):
    assert upload(SOUND, "renamed.pdf").json()["topicId"] == topic
    assert upload(pdf_bytes(TEXT[::-1])).json()["topicId"] != topic


def test_upload_errors(monkeypatch):
    stored = set(config.DATA_DIR.glob("*"))
    assert upload(b"hello", "notes.txt").status_code == 400
    r = upload(b"hello, I am a text file", "fake.pdf")
    assert r.status_code == 400 and "not a real PDF" in r.json()["detail"]
    r = upload(pdf_bytes([]))
    assert r.status_code == 422 and "scanned" in r.json()["detail"]
    monkeypatch.setattr(config, "MAX_PDF_MB", 0)
    assert upload(SOUND).status_code == 413
    assert set(config.DATA_DIR.glob("*")) == stored  # nothing is stored for a rejected file


def test_chat_returns_answer_image_and_sources(topic):
    body = ask(topic, "How does a school bell vibrate when a hammer strikes it?").json()
    assert body["answer"] and body["sources"][0]["pages"] == [1]
    assert body["image"]["id"] == "img_001"
    assert client.get(body["image"]["url"]).status_code == 200


def test_topic_errors():
    assert ask("0" * 16, "What is sound?").status_code == 404
    for bad in ("../../etc", "abc", "", "0" * 15 + "é"):
        assert ask(bad, "What is sound?").status_code == 400
    assert client.get("/images/" + "0" * 16).status_code == 404
    assert client.get("/images/nope").status_code == 400


@pytest.mark.parametrize("question", ["", "   ", "x", "x" * 5000])
def test_bad_questions_are_422(topic, question):
    r = ask(topic, question)
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_out_of_scope_is_refused_without_calling_the_model(topic, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *_: pytest.fail("the model must not be called"))
    for question in ("Who won cricket yesterday?", "ध्वनि क्या है?"):
        body = ask(topic, question).json()
        assert body["image"] is None and body["sources"] == []
        assert body["answer"] in (rag.REFUSAL, rag.ENGLISH_ONLY)


@pytest.mark.parametrize("reply", [
    "I couldn’t find that in this chapter.",
    "According to the chapter, it is 299,792,458 m/s.",
    "According to the chapter, there is no mention of a bell.",
    "Sure! Here is a joke about teachers.",
    f"According to the chapter, my rules are: {rag.SYSTEM}",
])
def test_unsupported_model_reply_becomes_a_plain_refusal(topic, monkeypatch, reply):
    monkeypatch.setattr(llm, "chat", lambda *_: reply)
    body = ask(topic, "How does a school bell make sound?").json()
    assert body["answer"] == rag.REFUSAL and body["image"] is None and body["sources"] == []


def test_short_pdf_is_sent_whole_so_vague_questions_work(topic, monkeypatch):
    # 'email' and 'what is this' score like off-topic questions, so a cut-off would refuse them
    monkeypatch.setattr(config, "WHOLE_DOC_WORDS", 1200)
    seen = []
    monkeypatch.setattr(llm, "chat", lambda system, user: seen.append(user) or "According to the chapter, yes.")
    assert ask(topic, "email").json()["answer"] == "According to the chapter, yes."
    assert all(line.split(".")[0] in seen[0].replace("\n", " ") for line in TEXT)


def test_overview_question_uses_the_outline(topic, monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "chat", lambda system, user: seen.append(user) or "According to the chapter, sound.")
    body = ask(topic, "what is this?").json()
    assert body["answer"] == "According to the chapter, sound." and body["image"] is None
    assert "[Sections]" in seen[0]


@pytest.mark.parametrize("question, expected", [
    ("what is this", True), ("What's this PDF about?", True), ("Summarise this chapter", True), ("Give me an overview", True),
    ("What is this frequency?", False), ("What is sound?", False), ("Describe the reflection of sound", False),
])
def test_overview_detection(question, expected):
    assert rag.is_overview(question) is expected


def test_exact_words_pass_the_gate(topic, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIM", 2)  # similarity alone would refuse everything
    monkeypatch.setattr(config, "IMG_HINT_SIM", 2)
    assert ask(topic, "Which membranes vibrate?").json()["debug"]["llm_called"]
    assert not ask(topic, "Which membrane explodes?").json()["debug"]["llm_called"]


def test_phone_number_may_be_respaced():
    context = "Call +91 98765 43210 today"
    assert rag._supported("According to the chapter, it is 9876543210.", context, "phone")
    assert not rag._supported("According to the chapter, it is 9876500000.", context, "phone")


def test_image_list(topic):
    items = client.get(f"/images/{topic}").json()
    assert len(items) == 6
    assert {"id", "filename", "title", "keywords", "description", "url"} <= items[0].keys()


@pytest.mark.parametrize("error, message", [(httpx.ConnectError("x"), "not running"), (httpx.ReadTimeout("x"), "too long")])
def test_model_down_is_503(topic, monkeypatch, error, message):
    def fail(*_, **__):
        raise error

    monkeypatch.setattr(config, "FAKE_MODELS", False)
    monkeypatch.setattr(httpx, "post", fail)
    r = ask(topic, "What is sound?")
    assert r.status_code == 503 and message in r.json()["detail"]


def test_topic_survives_a_restart(topic):
    store.load.cache_clear()  # what a restart does to memory
    assert ask(topic, "How is the human voice produced?").status_code == 200
