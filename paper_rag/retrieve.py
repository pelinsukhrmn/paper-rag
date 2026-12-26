"""Dense, BM25 and hybrid retrieval, with optional cross-encoder reranking."""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from qdrant_client.models import FieldCondition, Filter, MatchValue
from rank_bm25 import BM25Okapi

from .config import CANDIDATES, INDEX_DIR, RERANKER, RRF_K
from .index import COLLECTION, embed, open_index
from .pdf import Chunk

MODES = ("dense", "bm25", "hybrid", "rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+(?:[.\-]\w+)*", text.lower())


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge rankings by rank only, because cosine and BM25 scores are not comparable."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


@lru_cache(maxsize=1)
def load_reranker(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


class Retriever:
    def __init__(self, index_dir: Path = INDEX_DIR, reranker: str = RERANKER):
        self.client, self.chunks, self.embedder = open_index(index_dir)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        self.reranker = reranker

    def close(self) -> None:
        self.client.close()

    def _dense(self, query: str, n: int, source: str | None) -> list[tuple[int, float]]:
        condition = (
            Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
            if source
            else None
        )
        vector = embed([query], self.embedder, query=True)[0].tolist()
        points = self.client.query_points(
            COLLECTION, query=vector, limit=n, query_filter=condition
        ).points
        return [(p.id, p.score) for p in points]

    def _bm25(self, query: str, n: int, source: str | None) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        allowed = (c.id for c in self.chunks if source is None or c.source == source)
        ranked = sorted(allowed, key=lambda i: -scores[i])[:n]
        return [(i, float(scores[i])) for i in ranked if scores[i] > 0]

    def search(
        self, query: str, k: int = 5, mode: str = "rerank", source: str | None = None
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = max(k, CANDIDATES)
        if mode == "dense":
            ranked = self._dense(query, n, source)
        elif mode == "bm25":
            ranked = self._bm25(query, n, source)
        else:
            ranked = reciprocal_rank_fusion(
                [
                    [i for i, _ in self._dense(query, n, source)],
                    [i for i, _ in self._bm25(query, n, source)],
                ]
            )
        if mode == "rerank" and ranked:
            ids = [i for i, _ in ranked[:n]]
            scores = load_reranker(self.reranker).predict(
                [(query, self.chunks[i].text) for i in ids]
            )
            ranked = sorted(zip(ids, map(float, scores), strict=True), key=lambda pair: -pair[1])
        return [Hit(self.chunks[i], score) for i, score in ranked[:k]]
