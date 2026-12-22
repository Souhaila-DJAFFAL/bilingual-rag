"""Keyword (BM25), dense (Qdrant) and hybrid search over the same chunks."""

from dataclasses import dataclass

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .documents import Chunk
from .embeddings import Embedder
from .text import tokenise

COLLECTION = "policies"
MODES = ("bm25_raw", "bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked lists by position. BM25 and cosine scores are not on the same scale."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, qdrant_url: str | None = None):
        self.chunks = chunks
        self.embedder = embedder
        self._by_id = {c.id: c for c in chunks}
        # Keyword indexes: one with Arabic-aware tokens, one naive for comparison.
        self._bm25 = {
            "bm25": BM25Okapi([tokenise(c.searchable) for c in chunks]),
            "bm25_raw": BM25Okapi([tokenise(c.searchable, light_stem=False) for c in chunks]),
        }
        # Without a URL, Qdrant runs inside the process.
        self._qdrant = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")
        vectors = embedder.encode([c.searchable for c in chunks])
        if self._qdrant.collection_exists(COLLECTION):
            self._qdrant.delete_collection(COLLECTION)
        self._qdrant.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        self._qdrant.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=i, vector=v.tolist(), payload={"id": c.id, "lang": c.lang})
                for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

    def _keyword(self, query: str, k: int, lang: str | None, mode: str) -> list[Hit]:
        scores = self._bm25[mode].get_scores(tokenise(query, light_stem=mode == "bm25"))
        hits = [
            Hit(c, float(s))
            for c, s in zip(self.chunks, scores, strict=True)
            if s > 0 and lang in (None, c.lang)
        ]
        return sorted(hits, key=lambda h: -h.score)[:k]

    def _dense(self, query: str, k: int, lang: str | None) -> list[Hit]:
        condition = None
        if lang:
            match = models.MatchValue(value=lang)
            condition = models.Filter(must=[models.FieldCondition(key="lang", match=match)])
        result = self._qdrant.query_points(
            COLLECTION,
            query=self.embedder.encode([query], is_query=True)[0].tolist(),
            query_filter=condition,
            limit=k,
        )
        return [Hit(self._by_id[p.payload["id"]], p.score) for p in result.points]

    def search(self, query: str, k: int = 5, lang: str | None = None, mode="hybrid") -> list[Hit]:
        """Return the k best chunks. `lang` limits the search to documents in one language."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode.startswith("bm25"):
            return self._keyword(query, k, lang, mode)
        if mode == "dense":
            return self._dense(query, k, lang)
        pool = max(20, k)
        rankings = [
            [h.chunk.id for h in self._keyword(query, pool, lang, "bm25")],
            [h.chunk.id for h in self._dense(query, pool, lang)],
        ]
        return [Hit(self._by_id[i], s) for i, s in reciprocal_rank_fusion(rankings)[:k]]
