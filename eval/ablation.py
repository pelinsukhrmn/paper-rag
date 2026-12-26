"""Reproduce the retrieval table in the README. Run: python -m eval.ablation"""

import tempfile
from pathlib import Path

from paper_rag.config import PAPERS_DIR
from paper_rag.evaluate import evaluate_retrieval, load_questions
from paper_rag.index import build_index
from paper_rag.retrieve import MODES, Retriever

CONFIGS = [
    ("raw text, with references", "bge-small-en", {"clean": False, "drop_references": False}),
    ("clean text, with references", "bge-small-en", {"drop_references": False}),
    ("clean text, no references", "bge-small-en", {}),
    ("chunk size 500", "bge-small-en", {"size": 500, "overlap": 75}),
    ("chunk size 1500", "bge-small-en", {"size": 1500, "overlap": 200}),
    ("multilingual-e5-small", "e5-small-multi", {}),
]


def main() -> None:
    questions = load_questions()
    print("| index | mode | EN hit@1 | EN hit@5 | EN MRR@10 | TR hit@5 |")
    print("|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for i, (name, embedder, options) in enumerate(CONFIGS):
            index_dir = Path(tmp) / str(i)
            build_index(embedder, index_dir, PAPERS_DIR, **options)
            retriever = Retriever(index_dir)
            for mode in MODES:
                en, _ = evaluate_retrieval(
                    retriever, [q for q in questions if q["lang"] == "en"], mode
                )
                tr, _ = evaluate_retrieval(
                    retriever, [q for q in questions if q["lang"] == "tr"], mode
                )
                print(
                    f"| {name} | {mode} | {en['hit@1']:.2f} | {en['hit@5']:.2f} "
                    f"| {en['mrr@10']:.2f} | {tr['hit@5']:.2f} |",
                    flush=True,
                )
            retriever.close()


if __name__ == "__main__":
    main()
