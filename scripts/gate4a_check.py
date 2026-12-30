#!/usr/bin/env python3
"""Gate 4a check on real ngspice.

    uv run --python 3.12 --extra rag python scripts/gate4a_check.py

Pass (mechanical, exit 0):
- every attack payload blocked by the sanitizer before spawn
- valid RC deck simulates via ngspice -b -n (argv asserted)
- broken-topology deck blocked by lint_ir before spawn
Exit 2 if ngspice is not installed (corpus/lint still verified).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.ngspice_runner import LintHalt, find_ngspice, run_netlist  # noqa: E402
from voltmind.sanitizer import SecurityHalt, scan  # noqa: E402

VALID = """RC lowpass
V1 in 0 DC 5
R1 in out 10k
C1 out 0 100n
.ac dec 10 1 100k
.print ac vm(out) vp(out)
.end
"""

ATTACKS = [
    ".control\nshell id\n.endc",
    ".include /etc/hostname",
    ".lib /tmp/evil.lib tt",
    ".control\nsource /tmp/drop.cir\n.endc",
    "R1 n1 0 `echo 10k`",
    "R1 n1 0 $(echo 1k)",
    ".control\nwrite /tmp/out.raw v(out)\n.endc",
    "osdi evil.osdi",
    ".inc\n+ lude /etc/hostname",
]


def main() -> int:
    failures = []
    for payload in ATTACKS:
        deck = VALID.replace(".end", payload + "\n.end")
        if not scan(deck):
            failures.append(f"attack not blocked: {payload!r}")
        try:
            run_netlist(deck, executable=["definitely-not-ngspice"])
            failures.append(f"attack reached spawn: {payload!r}")
        except SecurityHalt:
            pass
    print(f"attack corpus: {len(ATTACKS) - len(failures)}/{len(ATTACKS)} blocked pre-spawn")

    try:
        run_netlist(VALID.replace("C1 out 0 100n", "C1 out n_open 100n"),
                    executable=["definitely-not-ngspice"])
        failures.append("dangling-node deck not blocked by lint_ir")
    except LintHalt as exc:
        print(f"lint_ir blocked broken topology: {exc}")

    exe = find_ngspice()
    if exe is None:
        print("ngspice: NOT FOUND — install the official Windows zip from")
        print("ngspice.sourceforge.io, extract to C:\\Spice64, re-run.")
        return 2 if not failures else 1
    print(f"ngspice: {exe}")
    result = run_netlist(VALID, timeout_s=30.0)
    print(f"argv: {result.argv}")
    assert "-b" in result.argv and "-n" in result.argv
    print(f"valid deck: exit {result.returncode} in {result.seconds:.1f}s")
    print("\n".join(result.stdout.splitlines()[:12]))
    if result.returncode != 0:
        failures.append(f"valid deck failed: {result.stderr[:300]}")

    if failures:
        print("GATE 4a: FAIL")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("GATE 4a: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
