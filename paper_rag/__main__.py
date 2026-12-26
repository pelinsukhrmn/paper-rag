import argparse
import json
import sys

from .config import DEFAULT_EMBEDDER, EMBEDDERS, PAPERS, ROOT
from .retrieve import MODES


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="paper_rag", description="Ask questions about CV papers")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download the papers from arXiv")

    p = sub.add_parser("index", help="chunk, embed and index the papers")
    p.add_argument("--embedder", choices=EMBEDDERS, default=DEFAULT_EMBEDDER)

    for name, text in (("search", "show matching passages"), ("ask", "answer with citations")):
        p = sub.add_parser(name, help=text)
        p.add_argument("question")
        p.add_argument("-k", type=int, default=5)
        p.add_argument("--mode", choices=MODES, default="rerank")
        p.add_argument("--paper", choices=PAPERS)
        if name == "ask":
            p.add_argument("--backend", choices=("ollama", "hf"), default="ollama")

    p = sub.add_parser("eval", help="measure retrieval (and optionally answers)")
    p.add_argument("--answers", choices=("ollama", "hf"), help="also evaluate this LLM backend")
    p.add_argument("--misses", action="store_true", help="list questions missed in the top 5")
    args = parser.parse_args()

    if args.command == "download":
        from .download import download_papers

        return download_papers()
    if args.command == "index":
        from .index import build_index

        chunks = build_index(args.embedder)
        print(f"{len(chunks)} chunks from {len({c.source for c in chunks})} papers")
        return None

    from .retrieve import Retriever

    retriever = Retriever()
    try:
        if args.command == "eval":
            run_eval(retriever, args)
        else:
            run_query(retriever, args)
    finally:
        retriever.close()


def run_query(retriever, args) -> None:
    hits = retriever.search(args.question, args.k, args.mode, args.paper)
    if args.command == "search":
        for i, h in enumerate(hits, 1):
            print(f"\n[{i}] {h.chunk.source} p. {h.chunk.page}  score={h.score:.3f}")
            print(h.chunk.text[:400])
        return
    from .generate import answer

    result = answer(args.question, hits, args.backend)
    print(f"\n{result.text}\n")
    if result.source:
        chunk = hits[result.source - 1].chunk
        print(f"Source: {chunk.source}, p. {chunk.page}")


def run_eval(retriever, args) -> None:
    from .evaluate import evaluate_answers, evaluate_retrieval, load_questions

    questions = load_questions()
    for lang in ("en", "tr"):
        subset = [q for q in questions if q["lang"] == lang]
        print(f"\n{lang}: {sum(bool(q['source']) for q in subset)} answerable questions")
        for mode in MODES:
            metrics, ranks = evaluate_retrieval(retriever, subset, mode)
            print(f"  {mode:<7}" + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
            if args.misses:
                for q, rank in ranks:
                    if rank is None or rank > 5:
                        print(f"      rank={rank}  {q['question']}")
    if args.answers:
        for lang in ("en", "tr"):
            subset = [q for q in questions if q["lang"] == lang]
            summary, rows = evaluate_answers(retriever, subset, args.answers)
            print(f"\nAnswers, {lang}:", json.dumps(summary, indent=2))
            out = ROOT / "eval" / f"answers_{args.answers}_{lang}.jsonl"
            lines = [json.dumps(r, ensure_ascii=False) for r in rows]
            out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
