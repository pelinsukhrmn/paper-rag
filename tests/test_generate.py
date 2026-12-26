import numpy as np

from paper_rag import generate
from paper_rag.generate import NO_ANSWER, answer, build_prompt, strip_paper_refs
from paper_rag.pdf import Chunk
from paper_rag.retrieve import Hit

HITS = [
    Hit(Chunk(0, "sam", 3, "SAM predicts masks [4]."), 1.0),
    Hit(Chunk(1, "sam", 4, "Boxes are prompts."), 0.5),
]


class FakeReranker:
    def predict(self, pairs):
        return np.array([len(set(a.split()) & set(b.split())) for a, b in pairs])


def use(monkeypatch, reply):
    monkeypatch.setitem(generate.BACKENDS, "fake", lambda system, prompt: reply)
    monkeypatch.setattr(generate, "load_reranker", lambda name: FakeReranker())


def test_prompt_contains_source_and_drops_the_papers_own_references():
    assert "(sam, page 3)\nSAM predicts masks." in build_prompt("q?", HITS)
    assert strip_paper_refs("YOLOX [24] and [1–3, 6] at [0.50 : 0.95]") == (
        "YOLOX and at [0.50 : 0.95]"
    )


def test_answer_points_to_the_supporting_passage(monkeypatch):
    use(monkeypatch, "Boxes are prompts.")
    result = answer("q?", HITS, "fake")
    assert (result.source, result.refused) == (2, False)


def test_refusal_has_no_source(monkeypatch):
    use(monkeypatch, NO_ANSWER)
    result = answer("q?", HITS, "fake")
    assert result.refused and result.source is None


def test_no_hits_means_refusal_without_calling_the_model():
    assert answer("q?", [], "does-not-exist").text == NO_ANSWER
