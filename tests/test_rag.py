import pytest
from fastapi.testclient import TestClient

from bilingual_rag.config import Settings
from bilingual_rag.documents import load_corpus
from bilingual_rag.embeddings import HashingEmbedder
from bilingual_rag.evaluate import load_questions, retrieval_scores
from bilingual_rag.generation import Draft, LLMGenerator, check_draft, parse_draft
from bilingual_rag.pipeline import RagPipeline
from bilingual_rag.retrieval import Retriever, reciprocal_rank_fusion
from bilingual_rag.text import detect_language, numbers, tokenise


@pytest.fixture(scope="module")
def retriever():
    return Retriever(load_corpus("data/corpus"), HashingEmbedder())


class FakeModel:
    """Returns prepared replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return type("Reply", (), {"text": self.replies.pop(0)})()


def test_arabic_variants_match():
    assert tokenise("الإجازة") == tokenise("اجازه") == tokenise("والإجازةُ")


def test_language_and_numbers():
    assert detect_language("ما هي سياسة VPN؟") == "ar"
    assert numbers("بين 09:00 و١٣:٠٠") == {"09:00", "13:00"}


def test_corpus_is_parallel():
    chunks = load_corpus("data/corpus")
    by_lang = {lang: {c.section: c for c in chunks if c.lang == lang} for lang in ("ar", "en")}
    assert by_lang["ar"].keys() == by_lang["en"].keys() and len(by_lang["ar"]) == 30
    for section, english in by_lang["en"].items():
        assert numbers(english.text) == numbers(by_lang["ar"][section].text), section


def test_question_facts_are_in_the_documents():
    english = {c.section: c.text for c in load_corpus("data/corpus") if c.lang == "en"}
    for q in load_questions():
        if q["section"]:
            assert set(q["facts"]) <= numbers(english[q["section"]]), q["id"]


def test_fusion_prefers_items_found_by_both():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0][0] == "b"


def test_language_filter(retriever):
    for mode in ("bm25", "dense", "hybrid"):
        hits = retriever.search("USB drives", k=5, lang="ar", mode=mode)
        assert all(h.chunk.lang == "ar" for h in hits)


def test_arabic_processing_beats_plain_split(retriever):
    arabic = [q for q in load_questions() if q["section"] and q["lang"] == "ar"]
    plain = retrieval_scores(retriever, arabic, "bm25_raw", "same")
    processed = retrieval_scores(retriever, arabic, "bm25", "same")
    assert processed["mrr@5"] > plain["mrr@5"]


@pytest.mark.parametrize(
    "draft, reason",
    [
        (Draft(answerable=False), "not_in_sources"),
        (Draft(answerable=True, answer="14 characters.", citations=[]), "invalid_citation"),
        (Draft(answerable=True, answer="14 characters.", citations=[9]), "invalid_citation"),
        (
            Draft(answerable=True, answer="At least 8 characters.", citations=[1]),
            "unsupported_number",
        ),
        (Draft(answerable=True, answer="At least 14 characters.", citations=[1]), None),
    ],
)
def test_answer_checks(retriever, draft, reason):
    question = "minimum characters passwords"
    hits = retriever.search(question, k=2, lang="en", mode="bm25")
    assert hits[0].chunk.section == "security#passwords"
    assert check_draft(draft, question, hits) == reason


def test_bad_json_is_retried_then_refused(retriever):
    hits = retriever.search("passwords", k=2)
    good = '```json\n{"answerable": true, "answer": "14", "citations": [1]}\n```'
    assert parse_draft(good).answer == "14"
    assert LLMGenerator(FakeModel("sorry", good), "fake").draft("q", hits, "en").answerable
    assert not LLMGenerator(FakeModel("sorry", "no"), "fake").draft("q", hits, "en").answerable


def test_invented_number_is_blocked_end_to_end(retriever):
    lie = '{"answerable": true, "answer": "You get 45 days.", "citations": [1]}'
    result = RagPipeline(retriever, LLMGenerator(FakeModel(lie), "fake")).ask("annual leave days?")
    assert result.refused and result.reason == "unsupported_number"


def test_api(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "hashing")
    monkeypatch.setenv("RAG_LLM_PROVIDER", "extractive")
    assert Settings().embedding_model == "hashing"
    from bilingual_rag.api import app

    with TestClient(app) as client:
        assert client.get("/health").json()["chunks"] == 60
        reply = client.post("/ask", json={"question": "Are personal USB drives blocked?"}).json()
        assert not reply["refused"] and reply["sources"][0]["section"] == "security#usb"
        assert client.post("/ask", json={"question": ""}).status_code == 422
