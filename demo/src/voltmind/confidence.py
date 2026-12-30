"""Verified / Cited / Unverified confidence labels (v1).

- Verified: claim checked by deterministic code (solver/sim) and passed.
- Cited: claim carries a verbatim source citation (RAG, v1.1).
- Unverified: LLM output with neither check nor citation.
"""

from __future__ import annotations

from enum import Enum


class Confidence(Enum):
    VERIFIED = "Verified"
    CITED = "Cited"
    UNVERIFIED = "Unverified"


def label(*, sim_passed: bool = False, solver_checked: bool = False,
          citation: str | None = None) -> Confidence:
    if sim_passed or solver_checked:
        return Confidence.VERIFIED
    if citation:
        return Confidence.CITED
    return Confidence.UNVERIFIED
