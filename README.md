# VoltMind

Offline-first ECE/ENI AI workbench: a local quantized LLM
(Ollama / llama.cpp) wrapped in deterministic tools — unit-aware
numerical solver, SPICE-as-a-compiler with a fail-closed security
boundary, and mechanically gated evaluation.

Target hardware baseline: HP Victus, Ryzen 5 5600H, RTX 3050 Laptop
(**4 GB VRAM**), **8 GB RAM**, Windows 11. Models load sequentially
with explicit eviction; nothing neural is co-resident.

See `PLAN.md` for build sequence, `AGENTS.md` for guardrails, and
`MILESTONES.md` for the full spec and gate definitions.

## Gate status

| Gate | Name | Status |
| :--- | :--- | :--- |
| 0 | Sequential loader + parser memory | **PASS on target hardware 2026-12-30** — 5/5 LLM cycles (peak VRAM 2430 MiB, 100% GPU offload), 5 full LLM→embeddings→reranker cycles (embeddings ~1.4s/650 MiB RSS, reranker ~0.3s/630 MiB, /api/ps empty at every handoff), 10-page PDF in 5 child batches (child peak RSS ~55 MiB) |
| 3 | `SymPy`/`Pint` solver | **PASS on target hardware 2026-12-30** (60 tests) |
| 4a | Sanitizer & IR linter | **PASS on target hardware 2026-12-30** (ngspice-47, argv -b -n asserted, valid deck simulated) |
| 5 | SPICE repair loop (11 classes, `pass@4 >= 8/11`) | **PASS 2026-12-30: pass@1 11/11, pass@4 11/11** (prompts gave component values; spec-only prompts are Gate 6) |
| 6 | Golden eval suite (JSONL in git) | **PASS 2026-12-30: pass@1 11/11, pass@4 11/11, injection 5/5** (after deterministic designer fix; LLM-only design scored 1/11) |
| 1–2 | Router + textbook RAG | v1.1 |
| 4b | Prompt-injection screen | With Gate 5/6 evals |
| 7 | Circuit Reader | v2 at earliest, after Gate 6 |

## Develop

Python 3.12 (pinned for wheel safety on Windows):

```bash
uv sync --python 3.12
uv run --python 3.12 pytest
uv run --python 3.12 python scripts/probe_env.py
```

Gate 0 step 1 pass condition: `pytest` green, and `probe_env.py` on
the target machine reports ~8 GiB RAM and ~4096 MiB VRAM.
