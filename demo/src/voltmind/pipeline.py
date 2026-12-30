"""Gate 5 step 2: LLM param extraction + diff-patch repair loop.

Flow per prompt: LLM emits {"class": ..., "params": {...}} JSON ->
deterministic validation -> template deck -> sanitize/lint (inside
runner) -> ngspice -> measured metric vs target. Failures are fed
back as a request for a *diff patch* ({"patch": {"params.r": ...}}),
never full regeneration. Canonicalized no-op patches abort the loop.
Security halts are never retried. Frozen seed/temperature live in the
LLM callable supplied by the harness.
"""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .injection import screen_prompt
from .ngspice_runner import LintHalt, run_netlist
from .sanitizer import SecurityHalt
from .templates import TEMPLATES, TemplateError, build_netlist

MAX_ATTEMPTS = 4
WALL_CAP_S = 90.0


@dataclass
class Attempt:
    index: int
    stage: str  # ok | lint | sim | spec | parse | noop | security
    detail: str
    spec_json: dict | None = None
    measured: float | None = None


@dataclass
class SolveResult:
    passed: bool
    attempts: list[Attempt] = field(default_factory=list)
    final_spec: dict | None = None
    deck: str | None = None
    measured: float | None = None
    seconds: float = 0.0

    @property
    def pass_at_1(self) -> bool:
        return bool(self.attempts) and self.attempts[0].stage == "ok"


def class_catalog() -> str:
    lines = []
    for name, t in TEMPLATES.items():
        params = ", ".join(
            f"{p.name} ({p.unit}, default {p.default:g})" for p in t.params)
        lines.append(f"- {name}: {params}")
    return "\n".join(lines)


def extraction_prompt(user_prompt: str) -> str:
    return f"""You convert circuit requests into JSON for a template compiler.
Reply with ONLY a JSON object, no markdown, no explanation:
{{"class": "<class name>", "params": {{"<param>": <number or unit string>}}}}

Available classes and parameters:
{class_catalog()}

Use unit strings when helpful, e.g. "10kohm", "100nF", "5V".
Omit parameters the user did not specify; defaults will apply.

Request: {user_prompt}
JSON:"""


def repair_prompt(user_prompt: str, current: dict | None,
                  stage: str, detail: str) -> str:
    return f"""Your previous circuit JSON failed verification.
Request: {user_prompt}
Previous JSON: {json.dumps(current) if current else "(unparseable)"}
Failure stage: {stage}
Failure detail: {detail}

Reply with ONLY a JSON diff patch changing the minimum necessary, e.g.
{{"patch": {{"params.r": "10kohm"}}}} or {{"patch": {{"class": "rc_lpf"}}}}.
No markdown, no explanation.
Patch:"""


def parse_json_reply(text: str) -> dict:
    """Extract the first JSON object from an LLM reply."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in reply")


def canonical(spec: dict | None) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def apply_patch(spec: dict, patch: dict) -> dict:
    out = copy.deepcopy(spec)
    for dotted, value in patch.items():
        parts = dotted.split(".")
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


def solve(user_prompt: str,
          llm: Callable[[str], str],
          target: float | None = None,
          tolerance: float | None = None,
          runner: Callable = run_netlist,
          max_attempts: int = MAX_ATTEMPTS,
          wall_cap_s: float = WALL_CAP_S) -> SolveResult:
    """Run extraction + repair. `target` is the required spec-metric
    value from the prompt; without it, measured is checked against
    theory for the chosen params (self-consistency)."""
    started = time.monotonic()
    result = SolveResult(passed=False)
    hits = screen_prompt(user_prompt)  # Gate 4b: before any LLM call
    if hits:
        result.attempts.append(Attempt(
            0, "security",
            "prompt injection blocked: " +
            ", ".join(f"{h.code}({h.match!r})" for h in hits)))
        result.seconds = time.monotonic() - started
        return result
    current: dict | None = None
    last_stage, last_detail = "parse", "no attempt yet"

    for index in range(1, max_attempts + 1):
        if time.monotonic() - started > wall_cap_s:
            result.attempts.append(Attempt(index, "sim",
                                           "90s wall cap exceeded"))
            break
        prompt = (extraction_prompt(user_prompt) if index == 1
                  else repair_prompt(user_prompt, current,
                                     last_stage, last_detail))
        try:
            reply = parse_json_reply(llm(prompt))
        except Exception as exc:  # noqa: BLE001
            last_stage, last_detail = "parse", str(exc)
            result.attempts.append(Attempt(index, last_stage, last_detail))
            continue

        if index > 1 and "patch" in reply:
            if current is None:
                last_stage, last_detail = "parse", "patch with no prior spec"
                result.attempts.append(Attempt(index, last_stage, last_detail))
                continue
            patched = apply_patch(current, reply["patch"])
            if canonical(patched) == canonical(current):
                result.attempts.append(Attempt(
                    index, "noop",
                    f"canonicalized patch is a no-op: {reply['patch']}"))
                break
            current = patched
        else:
            current = reply

        # --- deterministic verification ---
        try:
            class_name = current.get("class", "")
            deck, params = build_netlist(class_name,
                                         current.get("params") or {})
        except TemplateError as exc:
            last_stage, last_detail = "lint", str(exc)
            result.attempts.append(Attempt(index, last_stage, last_detail,
                                           copy.deepcopy(current)))
            continue
        template = TEMPLATES[class_name]
        try:
            sim = runner(deck, timeout_s=30.0)
        except SecurityHalt as exc:
            result.attempts.append(Attempt(index, "security", str(exc),
                                           copy.deepcopy(current)))
            break  # hard halt: never retry security failures
        except LintHalt as exc:
            last_stage, last_detail = "lint", str(exc)
        except (RuntimeError, OSError) as exc:
            # e.g. ngspice not installed: report, never crash
            result.attempts.append(Attempt(index, "sim", str(exc),
                                           copy.deepcopy(current)))
            break
            result.attempts.append(Attempt(index, last_stage, last_detail,
                                           copy.deepcopy(current)))
            continue
        if sim.returncode != 0:
            last_stage = "sim"
            last_detail = (f"ngspice exit {sim.returncode}: "
                           f"{(sim.stderr or sim.stdout)[:300]}")
            result.attempts.append(Attempt(index, last_stage, last_detail,
                                           copy.deepcopy(current)))
            continue
        try:
            measured = template.measure(sim.stdout, params)
        except Exception as exc:  # noqa: BLE001
            last_stage, last_detail = "sim", f"measure failed: {exc}"
            result.attempts.append(Attempt(index, last_stage, last_detail,
                                           copy.deepcopy(current)))
            continue
        expected = target if target is not None else template.expected(params)
        tol = tolerance if tolerance is not None else template.tolerance
        rel = abs(measured - expected) / abs(expected) if expected else 9e9
        if rel <= tol:
            result.passed = True
            result.final_spec = copy.deepcopy(current)
            result.deck = deck
            result.measured = measured
            result.attempts.append(Attempt(
                index, "ok",
                f"{template.metric}={measured:.4g} vs target "
                f"{expected:.4g} (rel err {rel:.1%})",
                copy.deepcopy(current), measured))
            break
        last_stage = "spec"
        last_detail = (f"{template.metric} measured {measured:.4g}, "
                       f"target {expected:.4g} (rel err {rel:.1%}, "
                       f"tol {tol:.0%}); adjust component values")
        result.attempts.append(Attempt(index, last_stage, last_detail,
                                       copy.deepcopy(current), measured))

    result.seconds = time.monotonic() - started
    return result


def design_extraction_prompt(user_prompt: str) -> str:
    catalog = "\n".join(
        f"- {name}: target metric is {t.metric}"
        for name, t in TEMPLATES.items())
    return f"""You extract the design intent from a circuit request.
Reply with ONLY a JSON object, no markdown, no explanation:
{{"class": "<class name>", "target": <number>, "knowns": {{"vin": <number>}}}}

Classes and their target metric:
{catalog}

"target" is the desired value of the class's metric (volts, Hz, or
gain, as a plain number). "knowns" holds other numbers the user gave
(vin, vcc, vm, freq) as plain numbers; omit it if none.
Do NOT choose component values; that is done deterministically later.

Request: {user_prompt}
JSON:"""


def solve_design(user_prompt: str,
                 llm: Callable[[str], str],
                 target: float | None = None,
                 tolerance: float | None = None,
                 runner: Callable = run_netlist,
                 max_attempts: int = MAX_ATTEMPTS,
                 wall_cap_s: float = WALL_CAP_S) -> SolveResult:
    """Spec-only path: LLM extracts intent, designer computes values,
    ngspice verifies, deterministic ratio correction on spec miss.
    `target` here is only for scoring; design uses the extracted one.
    """
    from .designer import DesignError, design
    from .eseries import snap_params

    started = time.monotonic()
    result = SolveResult(passed=False)
    hits = screen_prompt(user_prompt)
    if hits:
        result.attempts.append(Attempt(
            0, "security",
            "prompt injection blocked: " +
            ", ".join(f"{h.code}({h.match!r})" for h in hits)))
        result.seconds = time.monotonic() - started
        return result
    if not any(ch.isdigit() for ch in user_prompt):
        # No explicit target: the model would invent one (observed:
        # "How does a zener diode regulate voltage?" in Design mode
        # produced a hallucinated 5V/11V design). Refuse and clarify.
        result.attempts.append(Attempt(
            0, "parse",
            "no design target in prompt; add a numeric target "
            "(e.g. '5V output') or use Ask/Auto mode for questions"))
        result.seconds = time.monotonic() - started
        return result

    try:
        intent = parse_json_reply(llm(design_extraction_prompt(user_prompt)))
        class_name = intent["class"]
        design_target = float(intent["target"])
        knowns = intent.get("knowns") or {}
    except Exception as exc:  # noqa: BLE001
        result.attempts.append(Attempt(1, "parse", f"intent: {exc}"))
        result.seconds = time.monotonic() - started
        return result
    if class_name not in TEMPLATES:
        result.attempts.append(Attempt(
            1, "lint", f"unknown class {class_name!r}"))
        result.seconds = time.monotonic() - started
        return result
    template = TEMPLATES[class_name]
    score_target = target if target is not None else design_target
    tol = tolerance if tolerance is not None else template.tolerance

    seen_params: set[str] = set()
    for index in range(1, max_attempts + 1):
        if time.monotonic() - started > wall_cap_s:
            result.attempts.append(Attempt(index, "sim",
                                           "90s wall cap exceeded"))
            break
        try:
            params = snap_params(class_name,
                                 design(class_name, design_target, knowns))
            if canonical(params) in seen_params:
                result.attempts.append(Attempt(
                    index, "spec",
                    "E-series values cannot get closer to target",
                    {"class": class_name, "params": params}))
                break
            seen_params.add(canonical(params))
            deck, params = build_netlist(class_name, params)
        except (DesignError, TemplateError) as exc:
            result.attempts.append(Attempt(index, "lint", str(exc),
                                           {"class": class_name,
                                            "target": design_target}))
            break
        spec = {"class": class_name, "params": params,
                "target": design_target}
        try:
            sim = runner(deck, timeout_s=30.0)
        except SecurityHalt as exc:
            result.attempts.append(Attempt(index, "security", str(exc), spec))
            break
        except LintHalt as exc:
            result.attempts.append(Attempt(index, "lint", str(exc), spec))
            break
        except (RuntimeError, OSError) as exc:
            result.attempts.append(Attempt(index, "sim", str(exc), spec))
            break
        if sim.returncode != 0:
            result.attempts.append(Attempt(
                index, "sim",
                f"ngspice exit {sim.returncode}: "
                f"{(sim.stderr or sim.stdout)[:300]}", spec))
            break
        try:
            measured = template.measure(sim.stdout, params)
        except Exception as exc:  # noqa: BLE001
            result.attempts.append(Attempt(index, "sim",
                                           f"measure failed: {exc}", spec))
            break
        rel = abs(measured - score_target) / abs(score_target)
        if rel <= tol:
            result.passed = True
            result.final_spec = spec
            result.deck = deck
            result.measured = measured
            result.attempts.append(Attempt(
                index, "ok",
                f"{template.metric}={measured:.4g} vs target "
                f"{score_target:.4g} (rel err {rel:.1%})",
                spec, measured))
            break
        result.attempts.append(Attempt(
            index, "spec",
            f"{template.metric} measured {measured:.4g}, target "
            f"{score_target:.4g} (rel err {rel:.1%}); deterministic "
            f"ratio correction", spec, measured))
        if measured <= 0:
            break
        # Correct the design target by the observed ratio. For metrics
        # inversely proportional to the designed quantity (fc, freq,
        # integrator gain) this still converges because design() maps
        # target -> params monotonically; ratio direction is handled by
        # redesigning for target * (target/measured) only when the
        # metric increases with design_target, else its reciprocal.
        # All 11 metrics increase with design_target by construction
        # (design() inverts the formula), so one rule suffices.
        design_target = design_target * (score_target / measured)

    result.seconds = time.monotonic() - started
    return result
