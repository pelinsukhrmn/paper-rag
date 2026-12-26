from paper_rag.config import PAPERS
from paper_rag.evaluate import is_relevant, load_questions, retrieval_metrics
from paper_rag.pdf import Chunk


def test_metrics():
    m = retrieval_metrics([1, 4, None, 8])
    assert m["hit@1"] == 0.25
    assert m["hit@5"] == 0.5
    assert m["mrr@10"] == (1 + 1 / 4 + 1 / 8) / 4


def test_relevance_ignores_line_breaks_but_not_source():
    q = {"source": "sam", "evidence": ["50ms in a web browser"]}
    assert is_relevant(Chunk(0, "sam", 2, "∼50ms in a web brow-\nser"), q)
    assert not is_relevant(Chunk(0, "persam", 2, "50ms in a web browser"), q)


def test_question_file_is_well_formed():
    questions = load_questions()
    assert len(questions) > 50
    for q in questions:
        assert q["lang"] in {"en", "tr"}
        if q["source"]:
            assert q["source"] in PAPERS and q["evidence"] and q["answer"]
