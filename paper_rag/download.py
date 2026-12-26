import time
import urllib.request

from .config import PAPERS, PAPERS_DIR


def download_papers() -> None:
    PAPERS_DIR.mkdir(exist_ok=True)
    for name, arxiv_id in PAPERS.items():
        target = PAPERS_DIR / f"{name}.pdf"
        if target.exists():
            print(f"{name}: already there")
            continue
        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "paper-rag"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if not data.startswith(b"%PDF"):
            raise RuntimeError(f"{name}: arXiv did not return a PDF")
        target.write_bytes(data)
        print(f"{name}: {len(data) / 1e6:.1f} MB")
        time.sleep(3)  # arXiv asks automated clients to go slowly
