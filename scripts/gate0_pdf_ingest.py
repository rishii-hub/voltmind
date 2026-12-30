#!/usr/bin/env python3
"""Gate 0 step 4: out-of-process, page-batched PDF ingest.

    uv sync --python 3.12 --extra rag
    uv run --python 3.12 python scripts/gate0_pdf_ingest.py [book.pdf]

With no argument it generates a synthetic 10-page image-heavy PDF
(full-page rendered pattern + formula text layer per page) so the
gate is reproducible without a textbook file. Pass a real PDF path
to ingest that instead (first 10 pages).

Pass (mechanical, exit 0):
- 10 pages extracted in 5 child-process batches of 2 pages
- every page returns non-empty text; synthetic markers PAGE-1..10 found
- peak child RSS < 1.5 GiB per batch; parent peak RSS and VRAM logged
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.memory import (  # noqa: E402
    PeakTracker,
    format_bytes,
    process_rss_bytes,
    query_gpu_memory,
)
from voltmind.pdf_ingest import ingest_pdf  # noqa: E402

PAGES = 10
BATCH_SIZE = 2
CHILD_RSS_LIMIT = int(1.5 * 1024**3)


def make_synthetic_pdf(path: Path) -> None:
    import pymupdf as fitz

    doc = fitz.open()
    for i in range(1, PAGES + 1):
        page = doc.new_page(width=595, height=842)  # A4 points
        # Image-heavy: dense vector pattern across the whole page.
        for x in range(0, 595, 24):
            for y in range(0, 842, 24):
                shade = ((x * 7 + y * 13 + i * 31) % 200) / 255.0
                page.draw_rect(
                    fitz.Rect(x, y, x + 22, y + 22),
                    color=(shade, shade, 1 - shade),
                    fill=(shade, 1 - shade, shade),
                )
        page.insert_text(
            (72, 100),
            f"PAGE-{i} RC filter cutoff fc = 1/(2 pi R C), "
            f"example R=10k ohm C=100nF gives fc=159.15 Hz.",
            fontsize=13,
        )
    doc.save(path)
    doc.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", help="real PDF to ingest (first 10 pages)")
    parser.add_argument("--out", default="results/gate0-pdf-ingest.json")
    args = parser.parse_args()

    synthetic = args.pdf is None
    if synthetic:
        pdf_path = Path("results") / "synthetic-10page.pdf"
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            make_synthetic_pdf(pdf_path)
        except ImportError as exc:
            print(f"FAIL: PyMuPDF import failed: {exc}")
            return 1
        print(f"generated synthetic PDF: {pdf_path} "
              f"({format_bytes(pdf_path.stat().st_size)})")
    else:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"FAIL: no such file: {pdf_path}")
            return 1

    parent_tracker = PeakTracker()
    parent_tracker.observe(
        process_rss_bytes(),
        sum(g.used_mib for g in query_gpu_memory()) or None,
    )
    try:
        batches = ingest_pdf(pdf_path, PAGES, batch_size=BATCH_SIZE)
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        return 1
    parent_tracker.observe(
        process_rss_bytes(),
        sum(g.used_mib for g in query_gpu_memory()) or None,
    )

    failures: list[str] = []
    all_pages = [p for b in batches for p in b.pages]
    if len(batches) != PAGES // BATCH_SIZE:
        failures.append(f"{len(batches)} batches, want {PAGES // BATCH_SIZE}")
    if [p.page for p in all_pages] != list(range(1, PAGES + 1)):
        failures.append(f"pages extracted: {[p.page for p in all_pages]}")
    for p in all_pages:
        if not p.text.strip():
            failures.append(f"page {p.page}: empty text")
        if synthetic and f"PAGE-{p.page}" not in p.text:
            failures.append(f"page {p.page}: marker PAGE-{p.page} missing")
    for b in batches:
        print(
            f"batch pages {b.start_page}-{b.end_page}: {b.seconds:.1f}s, "
            f"child peak RSS {format_bytes(b.child_peak_rss_bytes)}"
        )
        if b.child_peak_rss_bytes >= CHILD_RSS_LIMIT:
            failures.append(
                f"batch {b.start_page}-{b.end_page}: child peak RSS "
                f"{format_bytes(b.child_peak_rss_bytes)} >= 1.5 GiB"
            )
    print(
        f"parent peak RSS {format_bytes(parent_tracker.peak_rss_bytes)}, "
        f"peak VRAM {parent_tracker.peak_vram_used_mib} MiB"
    )

    report = {
        "pdf": str(pdf_path),
        "synthetic": synthetic,
        "pages": PAGES,
        "batch_size": BATCH_SIZE,
        "batches": [
            {
                "start": b.start_page,
                "end": b.end_page,
                "seconds": round(b.seconds, 2),
                "child_peak_rss_bytes": b.child_peak_rss_bytes,
            }
            for b in batches
        ],
        "parent_peak_rss_bytes": parent_tracker.peak_rss_bytes,
        "peak_vram_used_mib": parent_tracker.peak_vram_used_mib,
        "failures": failures,
        "passed": not failures,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")
    if report["passed"]:
        print("GATE 0 STEP 4: PASS (10 pages, 5 child batches)")
        return 0
    print("GATE 0 STEP 4: FAIL")
    for failure in failures:
        print(f"  - {failure}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
