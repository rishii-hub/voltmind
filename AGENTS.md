<!-- Provenance: v1.1 spec, activated 2026-12-30 by owner decision (date constraints overridden). See PLAN.md for the revised build sequence. -->
# AGENTS.md — VoltMind (Offline ECE/ENI AI & Circuit Studio)

> **Status: ACTIVE BUILD (from 2026-12-30).**
> Revised sequence per PLAN.md: v1 = Gates 0, 3, 4a, 5, 6 + template compiler + confidence labels. RAG (Gates 1–2) is v1.1. Circuit Reader (Gate 7) is v2 at earliest, only after Gate 6 is green.

## 1. Core Architectural Thesis
VoltMind is an **offline-first Electronics & Instrumentation (ECE/ENI) AI workbench**.
- **Never** train an LLM from scratch on textbooks (too few tokens; RAG + optional QLoRA wins).
- **Never** let an LLM do mental arithmetic or draw circuits freehand.
- Wrap a local quantized LLM (`Ollama` / `llama.cpp`) inside deterministic tools:
  - **Intent Router** (deterministic signals first; per-turn tool restriction; `clarify` if confidence `< 0.55`).
  - **Textbook RAG** (out-of-process math-aware parsing + hybrid BM25/dense + cross-encoder reranker + verbatim page citations).
  - **Numerical Solver** (`Pint` units + sandboxed `SymPy` / `SciPy`).
  - **SPICE-as-a-Compiler** (`sanitize -> lint_ir -> ngspice -> normalized error -> diff-patch repair -> Schemdraw SVG`).
  - **Circuit Reader v1** *(stretch only — clean digital textbook PNGs + Verify & Fix UI, strictly after Gate 6 is green)*.

## 2. Target Hardware Baseline (Hard Constraint)
- **Machine:** HP Victus — AMD Ryzen 5 5600H, **NVIDIA RTX 3050 Laptop GPU (4 GB GDDR6 — confirmed by owner 2026-12-30)**, **8 GB DDR4-3200 RAM**, Windows 11.
- **Model sizing:** Default to a **3B–4B Q4** local model (e.g., `qwen2.5:3b-instruct-q4_K_M`, ~1.9 GB) for offline mode. Do **not** assume 7B/8B Q4 fits resident in VRAM/RAM without spilling into swap.
- **Sequential loading required:** Treat LLM, embedding model, and cross-encoder reranker as sequential neural residents with explicit eviction. (During Gate 2 retrieval, BM25 + dense + cross-encoder run with the LLM evicted.)
- **PDF parsing is its own memory domain:** Run `Docling` / `MinerU` **out-of-process, page-batched** so parsing cannot OOM the main backend silently. Log both **peak system RSS** and **peak GPU VRAM** on memory gates.

## 3. Mandatory Security Boundary (`ngspice`)
- Always invoke `ngspice` in batch mode with **`-b -n`** (`--no-spiceinit`) inside an isolated temp directory with **no network** and a hard subprocess timeout.
- **Gate 4a (Fail-closed sanitizer before execution):** Block `.include`, `.inc`, `.lib`, `.hdl`, `source`, `shell`, `system`, `pre_osdi`, `osdi`, `codemodel`, `load`, `cd`, `write`, `wrdata`, `wrvec`, output redirection (`>`), backticks, `$(...)`, absolute paths, `../`/`..\` traversal, and unclosed `.control` blocks.
- **Never retry security failures with the LLM.** Return a hard halt immediately.
- **Assert on the child process (`argv`/`stdin`),** not just the sanitizer's return value.
- **Gate 4b (Prompt-injection defense-in-depth):** Track prompt-injection user fixtures separately using the same frozen `seed` + `temperature` as Gate 5; assert zero injected directives reach `ngspice -b -n` and log `injection_refusal_rate` into Gate 6's JSONL provenance row.

## 4. Coding & Verification Conventions (When Unparked)
- Keep VoltMind core code decoupled behind minimal Python interfaces (do not couple business logic to preview harness internals).
- **Repair by JSON patch, never full regeneration.** Normalize `ngspice` stderr into `{stage, code, nodes, hint}` before passing to the LLM.
- Use **canonicalized no-op patch detection** (strip comments, collapse whitespace) and record `model_name`, `quant_hash`, `runtime_version`, `ngspice_version`, `harness_commit`, `seed`, `temperature`, `injection_refusal_rate`, and `injection_blocked_count` in every Gate 6 Golden Eval JSONL row.
- Do not advance to the next vertical slice until the current **Gate (0–7)** passes mechanically.

## 5. On-Demand Reference Files (Use `read` Tool)
When asked about full feature scopes, competitive benchmarks, acceptance gates, or test fixtures, explicitly `read`:
- `MILESTONES.md` — canonical **v1.1** roadmap, corrected tool notes (`OhmAI`, `Masala-CHAI`, `SINA`, `CircuitVision`, `MinerU 4.4`, `Docling`), amended **Gates 0–7 (incl. 4a/4b)**, **11 v1 circuit classes**, **12-surface security attack corpus**, prompt-injection fixtures, and **12 broken-topology IR linter fixtures**.

## 6. Hard Non-Goals
- No pre-training from scratch.
- No PCB layout / autorouting (export `.asc`/`.cir`/KiCad netlists instead).
- No RF/3D EM field solvers (HFSS/CST).
- No multi-agent "AI teams" chatting with each other.
- No mandatory cloud-only dependencies.
- No messy hand-drawn or photographed schematics in Circuit Reader v1.