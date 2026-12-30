# VoltMind Build Plan (revised 2026-12-30)

Owner decisions baked in: date constraints from spec v1.1 are overridden
(build starts now); RTX 3050 Laptop VRAM is **4 GB**; features are added
or removed based on real-world review after each gate — nothing below
v1 is a commitment.

Canonical guardrails remain `AGENTS.md` + `MILESTONES.md` (v1.1).
This file only changes **sequencing and scope**, not the guardrails:
sequential model loading with explicit eviction, deterministic tooling
over prompting, Gate 4a (netlist attacks + IR linter) kept separate
from Gate 4b (prompt-injection screen), `ngspice -b -n` isolated with
child-process assertions, Gate 7 never before Gate 6 is green.

## v1 — the wedge (build now)

Sequence: **Gate 0 → Gate 3 → Gate 4a → Gate 5 → Gate 6**, plus:

- **Template compiler as the product path.** The LLM selects a circuit
  class (11 classes, RC LPF/HPF split) and fills a JSON parameter spec
  under constrained decoding; deterministic code emits the netlist.
  Freeform netlist generation is a measured eval track, not the
  product path. Gate 5 threshold unchanged: `pass@4 >= 8/11`.
- **Confidence labels on every answer:** Verified (sim/tool-checked),
  Cited (page-matched), Unverified (model-only).
- Numerical solver (`Pint`/`SymPy`) from Gate 3.
- Golden evals as versioned JSONL in git with full provenance
  (model, quant hash, runtime, ngspice version, harness commit, seed,
  temperature, pass@1/pass@k, injection metrics, latency, peak
  RSS/VRAM).

## v1.1 — after v1 review

- Textbook RAG (Gates 1–2): router, out-of-process page-batched PDF
  parsing, hybrid BM25/dense + cross-encoder, verbatim citations.
- Curriculum packs (university/semester/subject), PYQ practice,
  formula sheets.
- Lab mode: viva simulator, fault injection, lab-report export.
- Mistake notebook + Anki export; E12/E24 snapping + BOM;
  Hinglish toggle; voice input.
- Optional BYOK cloud escalation on repeated verification failure
  (explicit per-query consent; offline stays the default).

## v2 — only if real-world review demands it

- Core as library + MCP server + KiCad/Open WebUI plugin.
- Public VoltBench release of the Gate 5/6 eval suite.
- Teacher/lab assignment auto-checking; LAN phone companion;
  one-click installer with hardware auto-detection.
- Circuit Reader (Gate 7) — clean digital PNGs only, after Gate 6.

## Review loop

After each gate passes mechanically, stop and review against real
use: keep, cut, or reorder upcoming features before starting the next
gate. One gate/step at a time; state exact files and the mechanical
pass/fail assertion before writing code for any step.
