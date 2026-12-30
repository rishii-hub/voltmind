"""Deterministic intent router: design vs textbook question.

Signals first, no LLM call. Confidence below threshold -> clarify.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DESIGN_VERBS = ("design", "build", "make me", "create", "generate",
                 "i need", "i want")
_CIRCUITS = ("filter", "amplifier", "op-amp", "opamp", "555", "timer",
             "rectifier", "regulator", "divider", "integrator",
             "oscillator", "circuit")
_QUESTION = ("what", "why", "how does", "how do", "explain", "define",
             "difference between", "state ", "derive", "theorem",
             "principle", "working of")
_NUMBER_UNIT = re.compile(
    r"\d\s*(khz|mhz|hz|v\b|volt|gain|db|ohm|kohm|uf|nf|pf)", re.I)


@dataclass
class Route:
    kind: str  # design | ask | clarify
    confidence: float
    reason: str


def route(prompt: str) -> Route:
    text = prompt.lower().strip()
    design = 0.0
    ask = 0.0
    reasons = []
    if any(v in text for v in _DESIGN_VERBS):
        design += 0.45
        reasons.append("design verb")
    if any(c in text for c in _CIRCUITS):
        design += 0.25
        reasons.append("circuit keyword")
    if _NUMBER_UNIT.search(text):
        design += 0.3
        reasons.append("numeric target")
    if any(q in text for q in _QUESTION):
        ask += 0.55
        reasons.append("question phrasing")
    if text.endswith("?"):
        ask += 0.2
        reasons.append("question mark")
    if design == 0 and ask == 0:
        return Route("clarify", 0.0, "no signals")
    if design >= ask:
        conf = design / (design + ask)
        kind = "design" if conf >= 0.55 else "clarify"
        return Route(kind, round(conf, 2), ", ".join(reasons))
    conf = ask / (design + ask)
    kind = "ask" if conf >= 0.55 else "clarify"
    return Route(kind, round(conf, 2), ", ".join(reasons))
