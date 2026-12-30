# VoltMind

Offline circuit design and textbook Q&A for ECE/ENI students, built
for an 8 GB RAM laptop with a 4 GB VRAM GPU. A local 3B model extracts
intent; deterministic code does the math, and every answer carries a
confidence label it has to earn:

- **Verified** — the circuit was simulated in ngspice with purchasable
  E-series parts and measured against the target
- **Cited** — the answer quotes your textbook verbatim, checked
  character-for-character against the page it cites
- **Unverified** — everything else, said plainly

No cloud APIs. Nothing leaves the machine.

![Design mode](docs/design.png)

## What it does

**Design** — describe a circuit with a numeric target ("Design an
astable 555 timer at 2kHz on 5V"). VoltMind identifies the class,
computes component values with inverse-design formulas, snaps them to
E24/E12 parts you can buy, simulates the exact deck in ngspice, and
shows the measured result, a step-by-step worked solution, a wired
schematic, a bill of materials, and the SPICE netlist. 16 classes:
voltage divider, RC low/high-pass, Sallen-Key, inverting /
non-inverting / summing op-amp, integrator, differentiator, Schmitt
trigger, common-emitter, emitter follower, half/full-wave rectifier,
zener regulator, astable 555.

**Ask** — index your textbook PDFs once, then ask questions. Retrieval
is hybrid BM25 + dense embeddings with a cross-encoder reranker for
weak matches; the model answers only from retrieved passages, and the
answer is labeled Cited only if its quote verifies verbatim against
the cited page. Questions the books don't cover get an honest
"Not in the indexed text."

Both modes have a **step-by-step / just-the-answer** toggle.

![Ask mode](docs/ask.png)

## Why deterministic

A 3B Q4 model is good at intent extraction and narration, and bad at
design arithmetic. Measured on this repo's golden suite: letting the
model choose component values scored pass@4 **1/11**; moving the
arithmetic into code (model extracts `{class, target, knowns}`,
formulas design, ngspice verifies) scored **16/16**. The same rule
applies to citations (verbatim substring checks, not trust), safety
(fail-closed netlist sanitizer + topology linter before ngspice ever
runs), and memory (LLM, embeddings, and reranker load sequentially
with explicit eviction — never co-resident on 8 GB).

## Quick start

Prerequisites: Python 3.12 via [uv](https://docs.astral.sh/uv/),
[Ollama](https://ollama.com), and
[ngspice](https://ngspice.sourceforge.io) (Windows: extract the
official zip to `C:\Spice64`, or set `VOLTMIND_NGSPICE`). On Windows,
install the Microsoft VC++ 2015–2022 redistributable if ONNX/PyMuPDF
DLLs fail to load.

```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
uv sync --python 3.12 --extra rag --extra ui
uv run --python 3.12 --extra rag --extra ui python -m voltmind.web
# open http://127.0.0.1:8765
```

Index textbooks (PDFs stay local, gitignored):

```bash
uv run --python 3.12 --extra rag python scripts/index_books.py books/your-book.pdf
uv run --python 3.12 --extra rag python scripts/ask.py "What is Thevenin's theorem?"
```

## Verification

Every claim above is gated by a mechanical check, run on the target
hardware (HP Victus, Ryzen 5 5600H, RTX 3050 Laptop 4 GB, 8 GB RAM):

| Gate | What | Result |
| :--- | :--- | :--- |
| 0 | Sequential LLM/embeddings/reranker loading, out-of-process PDF ingest | PASS — peak VRAM 2.4 GiB, eviction verified via `/api/ps` |
| 1–2 | Textbook RAG, verbatim citation verification | PASS — real books, 3,114 chunks, Cited answers |
| 3 | Unit-aware solver (Pint/SymPy) | PASS |
| 4a | Netlist sanitizer + topology linter, ngspice `-b -n` asserted on the child process | PASS — attack corpus blocked pre-spawn |
| 4b | Prompt-injection screen | PASS — 5/5 blocked |
| 5 | Template compiler, 11 classes | PASS — pass@1 11/11 |
| 6 | Golden spec-only evals, provenance in `results/gate6_runs.jsonl` | PASS — pass@1 16/16, injection 5/5 |

```bash
uv run --python 3.12 --extra rag --extra ui pytest -q        # 213 tests
uv run --python 3.12 --extra rag --extra ui python scripts/gate6_eval.py
uv run --python 3.12 python scripts/extreme_test.py          # fuzz/edge harness
```

## Design notes

- `AGENTS.md` — guardrails and the core thesis
- `PLAN.md` — build sequence (v1 design path, v1.1 RAG, v2 Circuit Reader)
- `MILESTONES.md` — full spec and gate definitions
- UI direction follows [unslop](https://github.com/heydamir/unslop)
  by Damir Sokolovsky (CC BY 4.0)

## License

MIT — see `LICENSE`.
