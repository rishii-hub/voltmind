#!/usr/bin/env python3
"""Gate 0 step 3: full sequential cycle, 5x (LLM -> embeddings -> reranker).

    uv sync --python 3.12 --extra rag
    uv run --python 3.12 python scripts/gate0_sequential_cycle.py

First run downloads the two CPU ONNX models (~220 MB total) into the
FastEmbed cache; later runs are offline.

Pass (mechanical, exit 0):
- 5/5 cycles; loader event sequence exactly
  load/evict llm, embeddings, reranker per cycle (15 loads, 15 evicts)
- /api/ps shows the LLM resident only during the LLM stage and empty
  during embeddings/reranker stages (eviction proven, not assumed)
- embeddings are 384-dim; reranker ranks the relevant doc first
- peak VRAM < 3900 MiB every cycle; peak RSS reported per stage
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.memory import (  # noqa: E402
    PeakTracker,
    format_bytes,
    process_rss_bytes,
    query_gpu_memory,
    rss_bytes_for_process_names,
)
from voltmind.ollama_client import OllamaClient, OllamaError  # noqa: E402
from voltmind.sequential import SequentialLoader  # noqa: E402
from voltmind.text_models import EmbeddingModel, RerankerModel  # noqa: E402

LLM_MODEL = "qwen2.5:3b-instruct-q4_K_M"
DOCS = [
    "The cutoff frequency of an RC low-pass filter is 1/(2 pi R C).",
    "A Zener diode regulates voltage in reverse breakdown.",
    "The 555 timer astable frequency depends on R1, R2 and C.",
    "Kirchhoff's current law: currents at a node sum to zero.",
]
QUERY = "RC low pass filter cutoff frequency formula"
PEAK_VRAM_LIMIT_MIB = 3900


def sample(tracker: PeakTracker) -> None:
    rss = process_rss_bytes() + rss_bytes_for_process_names(("ollama",))
    gpus = query_gpu_memory()
    tracker.observe(rss, sum(g.used_mib for g in gpus) if gpus else None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--out", default="results/gate0-sequential-cycle.json")
    args = parser.parse_args()

    client = OllamaClient()
    try:
        if LLM_MODEL not in client.installed_models():
            print(f"FAIL preflight: {LLM_MODEL!r} not installed")
            return 1
        if client.running_models():
            print("FAIL preflight: a model is already resident; stop it first")
            return 1
    except OllamaError as exc:
        print(f"FAIL preflight: {exc}")
        return 1

    loader = SequentialLoader()
    loader.register(
        "llm",
        load=lambda: client.load(LLM_MODEL, num_ctx=4096),
        evict=lambda handle: client.evict(LLM_MODEL, timeout_s=30.0),
    )
    loader.register(
        "embeddings", load=lambda: EmbeddingModel(), evict=lambda m: m.close()
    )
    loader.register(
        "reranker", load=lambda: RerankerModel(), evict=lambda m: m.close()
    )

    failures: list[str] = []
    report: dict = {"llm_model": LLM_MODEL, "cycles": []}

    for i in range(1, args.cycles + 1):
        stages = {}
        # --- LLM stage ---
        tracker = PeakTracker()
        t0 = time.monotonic()
        loader.acquire("llm")
        if not client.is_resident(LLM_MODEL):
            failures.append(f"cycle {i}: LLM not resident during LLM stage")
        gen = client.generate(
            LLM_MODEL, "State Ohm's law in one sentence.",
            seed=42, temperature=0.0, num_predict=16,
        )
        sample(tracker)
        stages["llm"] = {
            "seconds": round(time.monotonic() - t0, 2),
            "peak_rss_bytes": tracker.peak_rss_bytes,
            "peak_vram_used_mib": tracker.peak_vram_used_mib,
            "response": str(gen.get("response", "")).strip(),
        }
        # --- embeddings stage (acquiring evicts the LLM) ---
        tracker = PeakTracker()
        t0 = time.monotonic()
        embedder = loader.acquire("embeddings")
        if client.running_models():
            failures.append(f"cycle {i}: /api/ps not empty during embeddings")
        vectors = embedder.embed(DOCS)
        sample(tracker)
        if any(len(v) != 384 for v in vectors):
            failures.append(
                f"cycle {i}: embedding dims {[len(v) for v in vectors]}, want 384"
            )
        stages["embeddings"] = {
            "seconds": round(time.monotonic() - t0, 2),
            "peak_rss_bytes": tracker.peak_rss_bytes,
            "peak_vram_used_mib": tracker.peak_vram_used_mib,
            "dim": len(vectors[0]) if vectors else 0,
        }
        # --- reranker stage ---
        tracker = PeakTracker()
        t0 = time.monotonic()
        reranker = loader.acquire("reranker")
        if client.running_models():
            failures.append(f"cycle {i}: /api/ps not empty during reranker")
        scores = reranker.rerank(QUERY, DOCS)
        sample(tracker)
        best = max(range(len(scores)), key=lambda j: scores[j])
        if best != 0:
            failures.append(
                f"cycle {i}: reranker ranked doc {best} first, want doc 0"
            )
        stages["reranker"] = {
            "seconds": round(time.monotonic() - t0, 2),
            "peak_rss_bytes": tracker.peak_rss_bytes,
            "peak_vram_used_mib": tracker.peak_vram_used_mib,
            "scores": [round(s, 2) for s in scores],
        }
        loader.evict()
        report["cycles"].append({"cycle": i, "stages": stages})
        print(
            f"cycle {i}: "
            + " | ".join(
                f"{name} {s['seconds']}s RSS {format_bytes(s['peak_rss_bytes'])} "
                f"VRAM {s['peak_vram_used_mib']} MiB"
                for name, s in stages.items()
            )
        )
        for name, s in stages.items():
            if s["peak_vram_used_mib"] >= PEAK_VRAM_LIMIT_MIB:
                failures.append(
                    f"cycle {i} {name}: peak VRAM {s['peak_vram_used_mib']} "
                    f">= {PEAK_VRAM_LIMIT_MIB} MiB"
                )

    expected = [
        event
        for _ in range(args.cycles)
        for name in ("llm", "embeddings", "reranker")
        for event in (("load", name), ("evict", name))
    ]
    if loader.events != expected:
        failures.append(f"loader event sequence mismatch: {loader.events}")
    if loader.current is not None:
        failures.append("a resident remains after final evict")

    report["events"] = loader.events
    report["failures"] = failures
    report["passed"] = not failures
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")
    if report["passed"]:
        print(f"GATE 0 STEP 3: PASS ({args.cycles} full cycles, 15 loads/evicts)")
        return 0
    print("GATE 0 STEP 3: FAIL")
    for failure in failures:
        print(f"  - {failure}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
