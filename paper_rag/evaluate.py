"""Measure retrieval and answer quality on eval/questions.jsonl.

Each answerable question stores the paper it comes from and a short verbatim quote
("evidence"). A retrieved chunk counts as relevant if it is from that paper and contains
the quote. This does not depend on chunk ids, so different chunkings can be compared.
"""

import json
import re
import unicodedata
from pathlib import Path

from .config import QUESTIONS_FILE
from .generate import Answer, answer
from .pdf import Chunk
from .retrieve import Hit, Retriever


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def squash(text: str) -> str:
    """Letters and digits only, so line breaks and hyphenation cannot hide a match."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).lower())


def is_relevant(chunk: Chunk, question: dict) -> bool:
    text = squash(chunk.text)
    return chunk.source == question["source"] and any(
        squash(quote) in text for quote in question["evidence"]
    )


def first_relevant_rank(hits: list[Hit], question: dict) -> int | None:
    return next((r for r, h in enumerate(hits, 1) if is_relevant(h.chunk, question)), None)


def retrieval_metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "hit@1": sum(r is not None and r <= 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r is not None and r <= 10) / n,
    }


def evaluate_retrieval(retriever: Retriever, questions: list[dict], mode: str):
    answerable = [q for q in questions if q["source"]]
    ranks = [
        first_relevant_rank(retriever.search(q["question"], k=10, mode=mode), q) for q in answerable
    ]
    return retrieval_metrics(ranks), list(zip(answerable, ranks, strict=True))


def is_correct(result: Answer, question: dict) -> bool:
    text = result.text.lower()
    return not result.refused and all(re.search(pattern, text) for pattern in question["answer"])


def evaluate_answers(retriever, questions, backend: str, k: int = 5, mode: str = "rerank"):
    rows = []
    for q in questions:
        result = answer(q["question"], retriever.search(q["question"], k=k, mode=mode), backend)
        row = {
            "question": q["question"],
            "answerable": bool(q["source"]),
            "answer": result.text,
            "refused": result.refused,
        }
        if q["source"]:
            row["retrieved"] = first_relevant_rank(result.hits, q) is not None
            row["correct"] = is_correct(result, q)
            row["source_has_evidence"] = result.source is not None and is_relevant(
                result.hits[result.source - 1].chunk, q
            )
        rows.append(row)

    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    correct = [r for r in yes if r["correct"]]
    summary = {
        "answerable": len(yes),
        "correct": len(correct),
        "correct_and_source_has_evidence": sum(r["source_has_evidence"] for r in correct),
        "wrongly_refused": sum(r["refused"] for r in yes),
        "unanswerable": len(no),
        "correctly_refused": sum(r["refused"] for r in no),
    }
    return summary, rows
