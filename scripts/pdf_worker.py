#!/usr/bin/env python3
"""PDF extraction worker: one page batch per process invocation.

Usage: pdf_worker.py <pdf> <start_page> <end_page>   (1-based, inclusive)
Stdout: one JSON object {"pages": [{"page": n, "text": ...}], "rss_bytes": n}
Anything else on stdout breaks the parent protocol — keep prints out.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main(argv: list[str]) -> int:
    if len(argv) not in (4, 5):
        print("usage: pdf_worker.py <pdf> <start> <end>", file=sys.stderr)
        return 2
    pdf_path, start, end = argv[1], int(argv[2]), int(argv[3])
    try:
        import pymupdf as fitz
    except ImportError as exc:
        print(f"PyMuPDF import failed: {exc}", file=sys.stderr)
        return 3
    pages = []
    with fitz.open(pdf_path) as doc:
        for page_no in range(start, end + 1):
            page = doc[page_no - 1]
            # Render at 150 dpi too: image-heavy pages must cost real
            # memory in the child, which is what Gate 0 measures.
            if "--no-render" not in argv:
                pix = page.get_pixmap(dpi=150)
                _ = pix.samples[:1]
            pages.append({"page": page_no, "text": page.get_text()})
    from voltmind.memory import process_rss_bytes

    print(json.dumps({"pages": pages, "rss_bytes": process_rss_bytes()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
