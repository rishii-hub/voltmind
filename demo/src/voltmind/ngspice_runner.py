"""Wrapped ngspice runner (Gate 4a).

Invariants, asserted on the child process itself:
- sanitizer runs first; a blocked deck is never spawned (hard halt)
- argv is exactly [ngspice, -b, -n, deck] in an isolated temp dir
- hard timeout; minimal environment; deck content recorded in the
  result so tests can assert no forbidden token reached the child
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .lint_ir import LintError, lint_ir
from .sanitizer import sanitize


@dataclass(frozen=True)
class SimResult:
    argv: list[str]
    deck: str
    returncode: int
    stdout: str
    stderr: str
    seconds: float


class LintHalt(Exception):
    def __init__(self, errors: list[LintError]) -> None:
        self.errors = errors
        super().__init__(
            "netlist blocked by lint_ir: "
            + "; ".join(f"{e.code}: {e.message}" for e in errors)
        )


def find_ngspice() -> str | None:
    env = os.environ.get("VOLTMIND_NGSPICE")
    if env and Path(env).exists():
        return env
    for name in ("ngspice_con", "ngspice"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        r"C:\Spice64\bin\ngspice_con.exe",
        r"C:\Spice64\bin\ngspice.exe",
        str(Path.home() / "Spice64" / "bin" / "ngspice_con.exe"),
        str(Path.home() / "Spice64" / "bin" / "ngspice.exe"),
    ):
        if Path(candidate).exists():
            return candidate
    return None


def run_netlist(
    netlist: str,
    timeout_s: float = 30.0,
    executable: str | list[str] | None = None,
    lint: bool = True,
) -> SimResult:
    """Sanitize -> lint -> spawn ngspice -b -n in an isolated temp dir.

    `executable` may be a list prefix (used by tests with a fake child).
    """
    sanitize(netlist)  # raises SecurityHalt before any spawn
    if lint:
        errors = lint_ir(netlist)
        if errors:
            raise LintHalt(errors)
    if executable is None:
        found = find_ngspice()
        if found is None:
            raise RuntimeError(
                "ngspice not found (PATH, VOLTMIND_NGSPICE, or "
                r"C:\Spice64\bin). Install the official Windows zip from "
                "ngspice.sourceforge.io and extract to C:\\Spice64"
            )
        exe: list[str] = [found]
    elif isinstance(executable, str):
        exe = [executable]
    else:
        exe = list(executable)

    with tempfile.TemporaryDirectory(prefix="voltmind-sim-") as tmp:
        deck_path = Path(tmp) / "deck.cir"
        deck_path.write_text(netlist, encoding="utf-8")
        argv = [*exe, "-b", "-n", str(deck_path)]
        assert "-b" in argv and "-n" in argv
        env = {
            key: os.environ[key]
            for key in ("PATH", "SystemRoot", "TEMP", "TMP", "HOME")
            if key in os.environ
        }
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv, cwd=tmp, env=env, capture_output=True, text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"ngspice timed out after {timeout_s:.0f}s"
            ) from exc
        return SimResult(
            argv=argv,
            deck=netlist,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            seconds=time.monotonic() - t0,
        )
