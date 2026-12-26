import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "papers"
INDEX_DIR = ROOT / "index"
QUESTIONS_FILE = ROOT / "eval" / "questions.jsonl"

# file name -> arXiv id. The version is pinned so page numbers stay stable.
PAPERS = {
    "bytetrack": "2110.06864v3",
    "deepsort": "1703.07402v1",
    "mobile_sam": "2306.14289v2",
    "persam": "2305.03048v2",
    "sam": "2304.02643v1",
    "visdrone": "2001.06303v3",
    "yolo_world": "2401.17270v3",
}


@dataclass(frozen=True)
class Embedder:
    name: str
    query_prefix: str = ""
    passage_prefix: str = ""


EMBEDDERS = {
    "bge-small-en": Embedder(
        "BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "e5-small-multi": Embedder(
        "intfloat/multilingual-e5-small", query_prefix="query: ", passage_prefix="passage: "
    ),
}

DEFAULT_EMBEDDER = os.getenv("PAPER_RAG_EMBEDDER", "e5-small-multi")
RERANKER = os.getenv("PAPER_RAG_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
OLLAMA_MODEL = os.getenv("PAPER_RAG_OLLAMA_MODEL", "llama3.1:8b")
HF_MODEL = os.getenv("PAPER_RAG_HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
CANDIDATES = 30  # per retriever, before fusion / reranking
RRF_K = 60
