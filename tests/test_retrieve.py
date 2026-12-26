import pytest

from paper_rag import retrieve
from paper_rag.pdf import Chunk
from paper_rag.retrieve import Retriever, reciprocal_rank_fusion, tokenize


def test_rrf_prefers_items_found_by_both():
    fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])
    assert fused[0][0] == 2
    assert {i for i, _ in fused} == {1, 2, 3, 4, 5}


def test_tokenize_keeps_decimals_and_hyphenated_names():
    assert tokenize("Threshold 9.4877, YOLOX-X!") == ["threshold", "9.4877", "yolox-x"]


@pytest.fixture
def retriever(monkeypatch):
    from rank_bm25 import BM25Okapi

    texts = ["kalman filter tracks", "mask decoder prompt", "drone images city", "text encoder"]
    r = Retriever.__new__(Retriever)
    r.chunks = [Chunk(i, f"paper{i}", 1, t) for i, t in enumerate(texts)]
    r.bm25 = BM25Okapi([tokenize(t) for t in texts])
    r.reranker = "fake"
    monkeypatch.setattr(r, "_dense", lambda q, n, s: [(2, 0.9), (1, 0.8)], raising=False)

    class FakeReranker:
        def predict(self, pairs):
            return [1.0 if "mask" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(retrieve, "load_reranker", lambda name: FakeReranker())
    return r


def test_bm25_returns_only_matches_and_respects_source(retriever):
    assert [h.chunk.id for h in retriever.search("kalman", mode="bm25")] == [0]
    assert retriever.search("kalman", mode="bm25", source="paper1") == []


def test_reranker_changes_order(retriever):
    assert retriever.search("drone", mode="hybrid")[0].chunk.id == 2
    assert retriever.search("drone", mode="rerank")[0].chunk.id == 1


def test_unknown_mode(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")
