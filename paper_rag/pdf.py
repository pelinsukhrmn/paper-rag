"""PDF -> clean page text -> chunks."""

import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass
class Chunk:
    id: int
    source: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    """Undo typical PDF artefacts: ligatures, end-of-line hyphens, hard line breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


_REF_MARKERS = re.compile(
    r"arXiv preprint|In (?:Proceedings|Proc\.|CVPR|ICCV|ECCV|NeurIPS|ICLR|ICML|AAAI|WACV)"
    r"|\bpp\. ?\d+|pages \d+|\bet al\.,? (?:19|20)\d\d\.|, (?:19|20)\d\d\. ?\d?",
)


def is_reference_chunk(text: str) -> bool:
    """Bibliography text matches many queries by keyword but never answers one."""
    return len(_REF_MARKERS.findall(text)) >= 5


def read_pages(path: Path, clean: bool = True) -> list[tuple[int, str]]:
    with pymupdf.open(path) as pdf:
        pages = [(i, page.get_text()) for i, page in enumerate(pdf, start=1)]
    if clean:
        pages = [(i, clean_text(t)) for i, t in pages]
    return [(i, t) for i, t in pages if t.strip()]


def chunk_papers(
    paths: list[Path],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    clean: bool = True,
    drop_references: bool = True,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks: list[Chunk] = []
    for path in sorted(paths):
        # Chunks never cross a page, so every citation points to exactly one page.
        for page, text in read_pages(path, clean):
            for piece in splitter.split_text(text):
                if drop_references and is_reference_chunk(piece):
                    continue
                chunks.append(Chunk(len(chunks), path.stem, page, piece))
    return chunks
