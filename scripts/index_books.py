#!/usr/bin/env python3
"""Index whole books once into data/index.jsonl (gitignored).

    uv run --python 3.12 --extra rag python scripts/index_books.py books/*.pdf
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.pdf_ingest import ingest_pdf  # noqa: E402
from voltmind.rag import Index, chunk_pages  # noqa: E402
from voltmind.text_models import EmbeddingModel  # noqa: E402


def main() -> int:
    pdfs = [Path(p) for p in sys.argv[1:]]
    if not pdfs:
        print("usage: index_books.py book1.pdf [book2.pdf ...]")
        return 2
    import pymupdf

    chunks = []
    for pdf in pdfs:
        page_count = pymupdf.open(pdf).page_count
        print(f"{pdf.name}: {page_count} pages", flush=True)
        batches = ingest_pdf(
            pdf, page_count, batch_size=10, render=False,
            progress=lambda done, total: print(
                f"  ingested {done}/{total}", flush=True)
            if done % 100 == 0 or done == total else None)
        pages = [(p.page, p.text) for b in batches for p in b.pages]
        book_chunks = chunk_pages(pdf.name, pages)
        print(f"  -> {len(book_chunks)} chunks", flush=True)
        chunks.extend(book_chunks)

    embedder = EmbeddingModel()
    t0 = time.monotonic()
    for i in range(0, len(chunks), 256):
        batch = chunks[i:i + 256]
        for chunk, vec in zip(batch,
                              embedder.embed([c.text for c in batch])):
            chunk.embedding = vec
        print(f"  embedded {min(i + 256, len(chunks))}/{len(chunks)} "
              f"({time.monotonic() - t0:.0f}s)", flush=True)
    embedder.close()

    Index(chunks).save("data/index.jsonl")
    print(f"indexed {len(chunks)} chunks from {len(pdfs)} book(s) "
          f"-> data/index.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
