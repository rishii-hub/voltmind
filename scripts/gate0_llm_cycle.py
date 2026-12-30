#!/usr/bin/env python3
"""Gate 0 step 2: real LLM load/generate/evict cycles on the Victus.

    uv run --python 3.12 python scripts/gate0_llm_cycle.py

Pass (mechanical, exit 0):
- 5/5 cycles complete
- /api/ps empty after every evict, verified within 30s
- peak VRAM used < 3900 MiB (of 4096) in every cycle
- model actually GPU-resident (size_vram > 0); CPU spill is flagged

Peak RSS counts this process plus the Ollama service tree (Ollama is
not our child process). A JSON report lands in results/.
Close heavy apps first: with ~1.4 GiB RAM available, background apps
pollute the measurement and can force CPU spill.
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
    system_memory,
)
from voltmind.ollama_client import OllamaClient, OllamaError  # noqa: E402

PROMPT = "Explain Kirchhoff's current law in one sentence."
PEAK_VRAM_LIMIT_MIB = 3900


def sample(tracker: PeakTracker) -> dict:
    rss = process_rss_bytes() + rss_bytes_for_process_names(("ollama",))
    gpus = query_gpu_memory()
    vram_used = sum(g.used_mib for g in gpus) if gpus else None
    tracker.observe(rss, vram_used)
    return {
        "rss_bytes": rss,
        "vram_used_mib": vram_used,
        "ram_available_bytes": system_memory().available_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:3b-instruct-q4_K_M")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--out", default="results/gate0-llm-cycle.json")
    args = parser.parse_args()

    client = OllamaClient()
    try:
        version = client.version()
        installed = client.installed_models()
    except OllamaError as exc:
        print(f"FAIL preflight: {exc}")
        return 1
    if args.model not in installed:
        print(f"FAIL preflight: {args.model!r} not installed. Installed: {installed}")
        print(f"Pull it first: ollama pull {args.model}")
        return 1
    already = client.running_models()
    if already:
        print(f"FAIL preflight: models already resident: {[m.name for m in already]}")
        print("Stop them first (ollama stop <model>) so cycles start clean.")
        return 1

    print(f"Ollama {version} | model {args.model} | num_ctx {args.num_ctx}")
    print(f"RAM available at start: {format_bytes(system_memory().available_bytes)}")

    report = {
        "ollama_version": version,
        "model": args.model,
        "num_ctx": args.num_ctx,
        "cycles": [],
    }
    failures: list[str] = []

    for i in range(1, args.cycles + 1):
        tracker = PeakTracker()
        sample(tracker)
        t0 = time.monotonic()
        running = client.load(args.model, num_ctx=args.num_ctx)
        load_s = time.monotonic() - t0
        sample(tracker)

        t0 = time.monotonic()
        gen = client.generate(
            args.model, PROMPT, seed=42, temperature=0.0,
            num_ctx=args.num_ctx, num_predict=32,
        )
        gen_s = time.monotonic() - t0
        sample(tracker)
        running = next(
            (m for m in client.running_models() if m.name == args.model), running
        )

        try:
            evict_s = client.evict(args.model, timeout_s=30.0)
            evicted = True
        except OllamaError as exc:
            evict_s, evicted = None, False
            failures.append(f"cycle {i}: {exc}")
        after = sample(tracker)

        eval_count = int(gen.get("eval_count", 0))
        eval_ns = int(gen.get("eval_duration", 0))
        tok_s = eval_count / (eval_ns / 1e9) if eval_ns else 0.0
        offload = running.gpu_offload_fraction

        cycle = {
            "cycle": i,
            "load_s": round(load_s, 2),
            "generate_s": round(gen_s, 2),
            "tokens_per_s": round(tok_s, 1),
            "evict_verified_s": None if evict_s is None else round(evict_s, 2),
            "peak_rss_bytes": tracker.peak_rss_bytes,
            "peak_vram_used_mib": tracker.peak_vram_used_mib,
            "model_size_bytes": running.size_bytes,
            "model_size_vram_bytes": running.size_vram_bytes,
            "gpu_offload_fraction": round(offload, 3),
            "ram_available_after_bytes": after["ram_available_bytes"],
            "response": str(gen.get("response", "")).strip(),
        }
        report["cycles"].append(cycle)
        print(
            f"cycle {i}: load {load_s:.1f}s, {tok_s:.1f} tok/s, "
            f"peak VRAM {tracker.peak_vram_used_mib} MiB, "
            f"peak RSS {format_bytes(tracker.peak_rss_bytes)}, "
            f"GPU offload {offload:.0%}, "
            f"evict {'verified in %.1fs' % evict_s if evicted else 'FAILED'}"
        )
        if tracker.peak_vram_used_mib >= PEAK_VRAM_LIMIT_MIB:
            failures.append(
                f"cycle {i}: peak VRAM {tracker.peak_vram_used_mib} MiB "
                f">= {PEAK_VRAM_LIMIT_MIB} MiB limit"
            )
        if running.size_vram_bytes <= 0:
            failures.append(f"cycle {i}: model not GPU-resident (size_vram=0)")
        elif offload < 0.95:
            print(f"  WARNING cycle {i}: partial CPU spill, offload {offload:.0%}")
        if not evicted:
            break

    report["failures"] = failures
    report["passed"] = not failures and len(report["cycles"]) == args.cycles
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")
    if report["passed"]:
        print(f"GATE 0 STEP 2: PASS ({args.cycles}/{args.cycles} cycles)")
        return 0
    print("GATE 0 STEP 2: FAIL")
    for failure in failures:
        print(f"  - {failure}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
