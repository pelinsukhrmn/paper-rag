"""Build and open the index: Qdrant for vectors, a JSONL file for chunk text."""

import json
import shutil
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import DEFAULT_EMBEDDER, EMBEDDERS, INDEX_DIR, PAPERS_DIR
from .pdf import Chunk, chunk_papers

COLLECTION = "papers"


@lru_cache(maxsize=2)
def load_encoder(embedder: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDERS[embedder].name)


def embed(texts: list[str], embedder: str, query: bool = False):
    spec = EMBEDDERS[embedder]
    prefix = spec.query_prefix if query else spec.passage_prefix
    return load_encoder(embedder).encode(
        [prefix + t for t in texts], normalize_embeddings=True, batch_size=64
    )


def build_index(
    embedder: str = DEFAULT_EMBEDDER,
    index_dir: Path = INDEX_DIR,
    papers_dir: Path = PAPERS_DIR,
    **chunk_options,
) -> list[Chunk]:
    paths = list(papers_dir.glob("*.pdf"))
    if not paths:
        raise SystemExit("No PDFs in papers/. Run: python -m paper_rag download")
    chunks = chunk_papers(paths, **chunk_options)
    vectors = embed([c.text for c in chunks], embedder)

    # Always rebuild from scratch: appending would duplicate every chunk on a second run.
    shutil.rmtree(index_dir, ignore_errors=True)
    index_dir.mkdir(parents=True)
    client = QdrantClient(path=str(index_dir / "qdrant"))
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        [
            PointStruct(id=c.id, vector=v.tolist(), payload={"source": c.source, "page": c.page})
            for c, v in zip(chunks, vectors, strict=True)
        ],
    )
    client.close()
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    (index_dir / "meta.json").write_text(json.dumps({"embedder": embedder}))
    return chunks


def open_index(index_dir: Path = INDEX_DIR) -> tuple[QdrantClient, list[Chunk], str]:
    if not (index_dir / "meta.json").exists():
        raise SystemExit("Index not found. Run: python -m paper_rag index")
    embedder = json.loads((index_dir / "meta.json").read_text())["embedder"]
    with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    return QdrantClient(path=str(index_dir / "qdrant")), chunks, embedder
