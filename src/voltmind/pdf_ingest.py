"""Out-of-process, page-batched PDF ingestion (Gate 0 step 4).

The parser runs in a child process per page batch so a parser OOM or
hang cannot take down the backend, and peak child RSS is measured
from the parent while it runs. Backend for now is PyMuPDF text
extraction; Gate 2 swaps in the math-aware parser (Docling/MinerU)
behind this same batch protocol.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

WORKER = Path(__file__).resolve().parent.parent.parent / "scripts" / "pdf_worker.py"


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based
    text: str


@dataclass(frozen=True)
class BatchResult:
    start_page: int
    end_page: int  # inclusive, 1-based
    pages: list[PageText]
    child_peak_rss_bytes: int
    seconds: float


def plan_batches(page_count: int, batch_size: int = 2) -> list[tuple[int, int]]:
    """1-based inclusive (start, end) batches covering all pages."""
    if page_count < 0:
        raise ValueError("page_count must be >= 0")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return [
        (start, min(start + batch_size - 1, page_count))
        for start in range(1, page_count + 1, batch_size)
    ]


def parse_worker_output(stdout: str, start: int, end: int) -> list[PageText]:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"pdf worker returned non-JSON output: {stdout[:200]!r}") from exc
    pages = [
        PageText(page=int(p["page"]), text=str(p["text"]))
        for p in data.get("pages", [])
    ]
    expected = list(range(start, end + 1))
    if [p.page for p in pages] != expected:
        raise RuntimeError(
            f"pdf worker pages {[p.page for p in pages]} != expected {expected}"
        )
    return pages


def run_batch(
    pdf_path: str | Path,
    start: int,
    end: int,
    timeout_s: float = 120.0,
    python: str = sys.executable,
) -> BatchResult:
    """Extract pages [start, end] in a child process, sampling its RSS."""
    cmd = [python, str(WORKER), str(pdf_path), str(start), str(end)]
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    peak_rss = 0
    child = None
    if psutil is not None:
        try:
            child = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            child = None
    try:
        while proc.poll() is None:
            if time.monotonic() - t0 > timeout_s:
                proc.kill()
                raise RuntimeError(
                    f"pdf worker timed out after {timeout_s:.0f}s "
                    f"on pages {start}-{end}"
                )
            if child is not None:
                try:
                    peak_rss = max(peak_rss, child.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
            time.sleep(0.02)
        stdout, stderr = proc.communicate()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        raise
    if proc.returncode != 0:
        raise RuntimeError(
            f"pdf worker failed (exit {proc.returncode}) on pages "
            f"{start}-{end}: {stderr.strip()[:500]}"
        )
    pages = parse_worker_output(stdout, start, end)
    worker_rss = int(json.loads(stdout).get("rss_bytes", 0))
    return BatchResult(
        start_page=start,
        end_page=end,
        pages=pages,
        child_peak_rss_bytes=max(peak_rss, worker_rss),
        seconds=time.monotonic() - t0,
    )


def ingest_pdf(
    pdf_path: str | Path,
    page_count: int,
    batch_size: int = 2,
    timeout_s: float = 120.0,
) -> list[BatchResult]:
    return [
        run_batch(pdf_path, start, end, timeout_s=timeout_s)
        for start, end in plan_batches(page_count, batch_size)
    ]
