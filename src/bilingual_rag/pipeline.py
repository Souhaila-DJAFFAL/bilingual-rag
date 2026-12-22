"""Question in, checked answer out."""

from pydantic import BaseModel

from .config import Settings
from .documents import load_corpus
from .embeddings import make_embedder
from .generation import REFUSAL, Generator, check_draft, make_generator
from .retrieval import Retriever
from .text import detect_language


class Source(BaseModel):
    section: str
    lang: str
    title: str
    text: str


class Answer(BaseModel):
    answer: str
    refused: bool
    reason: str | None  # why it was refused
    sources: list[Source]


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator, top_k: int = 4):
        self.retriever, self.generator, self.top_k = retriever, generator, top_k

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RagPipeline":
        settings = settings or Settings()
        embedder = make_embedder(settings.embedding_model)
        retriever = Retriever(load_corpus(settings.corpus_dir), embedder, settings.qdrant_url)
        return cls(retriever, make_generator(settings), settings.top_k)

    def ask(self, question: str, doc_lang: str | None = None, mode: str = "hybrid") -> Answer:
        lang = detect_language(question)
        hits = self.retriever.search(question, self.top_k, doc_lang, mode)
        draft = self.generator.draft(question, hits, lang)
        reason = check_draft(draft, question, hits)
        if reason:
            return Answer(answer=REFUSAL[lang], refused=True, reason=reason, sources=[])
        cited = [hits[c - 1].chunk for c in dict.fromkeys(draft.citations)]
        sources = [
            Source(section=c.section, lang=c.lang, title=c.title, text=c.text) for c in cited
        ]
        return Answer(answer=draft.answer, refused=False, reason=None, sources=sources)
