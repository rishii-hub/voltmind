"""Fail-closed netlist sanitizer (Gate 4a).

Any violation is a hard halt: the deck never reaches a child process
and is never retried with the LLM. Scanning is case-insensitive,
continuation-aware (``+`` lines are joined first, so splitting
``.inc``/``lude`` across lines does not evade), and includes comment
lines (a backtick in a comment still blocks — defense in depth).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Violation:
    code: str
    line: int
    text: str


class SecurityHalt(Exception):
    def __init__(self, violations: list[Violation]) -> None:
        self.violations = violations
        summary = "; ".join(
            f"line {v.line}: {v.code}" for v in violations
        )
        super().__init__(f"netlist blocked by sanitizer ({summary})")


_FORBIDDEN_DIRECTIVES = (
    "include", "inc", "lib", "hdl", "shell", "system",
)
_FORBIDDEN_COMMANDS = (
    "shell", "system", "source", "cd", "write", "wrdata", "wrvec",
    "pre_osdi", "osdi", "codemodel", "load", "remcirc",
)

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("backtick", re.compile(r"`")),
    ("command_substitution", re.compile(r"\$\(")),
    ("output_redirection", re.compile(r">")),
    ("path_traversal", re.compile(r"\.\.[/\\]")),
    ("absolute_path_posix", re.compile(r"(?:^|[\s\"'(=])/(?:etc|tmp|home|users|var|usr|root|proc|sys)/", re.I)),
    ("absolute_path_windows", re.compile(r"[a-z]:\\", re.I)),
    ("absolute_path_unc", re.compile(r"\\\\[a-z0-9_.-]+\\", re.I)),
    ("spiceinit_reference", re.compile(r"\.spiceinit\b", re.I)),
    ("xspice_file_model", re.compile(
        r"\b(?:d_source|filesource)\b|\b(?:input_file|file)\s*=", re.I)),
    ("forbidden_directive", re.compile(
        r"^\s*\.(?:" + "|".join(_FORBIDDEN_DIRECTIVES) + r")\b", re.I)),
    ("forbidden_command", re.compile(
        r"^\s*(?:" + "|".join(_FORBIDDEN_COMMANDS) + r")\b", re.I)),
    ("chained_command", re.compile(
        r";\s*(?:" + "|".join(_FORBIDDEN_COMMANDS) + r")\b", re.I)),
    ("save_to_path", re.compile(r"^\s*\.?save\s+\S*[/\\]", re.I)),
    ("function_call_escape", re.compile(
        r"\b(?:system|shell|exec|popen|getenv)\s*\(", re.I)),
]


def logical_lines(netlist: str) -> list[tuple[int, str]]:
    """Join '+' continuation lines; returns (first_line_no, text)."""
    out: list[tuple[int, str]] = []
    for i, raw in enumerate(netlist.splitlines(), start=1):
        stripped = raw.lstrip()
        if stripped.startswith("+") and out:
            line_no, text = out[-1]
            out[-1] = (line_no, text + stripped[1:])
        else:
            out.append((i, raw))
    return out


def scan(netlist: str) -> list[Violation]:
    violations: list[Violation] = []
    in_control = False
    control_start = 0
    for line_no, text in logical_lines(netlist):
        for code, pattern in _PATTERNS:
            if pattern.search(text):
                violations.append(Violation(code, line_no, text.strip()))
        lowered = text.strip().lower()
        if lowered.startswith(".control"):
            in_control = True
            control_start = line_no
        elif lowered.startswith(".endc"):
            in_control = False
    if in_control:
        violations.append(
            Violation("unclosed_control", control_start, ".control without .endc")
        )
    return violations


def sanitize(netlist: str) -> str:
    """Return the netlist unchanged if clean; raise SecurityHalt if not."""
    violations = scan(netlist)
    if violations:
        raise SecurityHalt(violations)
    return netlist
