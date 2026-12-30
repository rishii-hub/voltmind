#!/usr/bin/env python3
"""Gate 5 step 1: all 11 template decks simulate and meet spec.

    uv run --python 3.12 --extra rag python scripts/gate5_templates_check.py

Each class: build default deck -> sanitize -> lint -> ngspice -b -n
-> measure spec metric from stdout -> compare with theory within the
template tolerance. Exit 0 iff 11/11.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.ngspice_runner import find_ngspice, run_netlist  # noqa: E402
from voltmind.templates import TEMPLATES, build_netlist  # noqa: E402


def main() -> int:
    if find_ngspice() is None:
        print("FAIL: ngspice not found")
        return 2
    passed = 0
    for name, template in TEMPLATES.items():
        deck, params = build_netlist(name)
        try:
            result = run_netlist(deck, timeout_s=30.0)
            if result.returncode != 0:
                raise RuntimeError(
                    f"ngspice exit {result.returncode}: "
                    f"{(result.stderr or result.stdout)[:300]}")
            measured = template.measure(result.stdout, params)
            expected = template.expected(params)
            rel = abs(measured - expected) / abs(expected)
            ok = rel <= template.tolerance
            passed += ok
            print(f"{'PASS' if ok else 'FAIL'} {name}: {template.metric} "
                  f"measured {measured:.4g}, expected {expected:.4g} "
                  f"(rel err {rel:.1%}, tol {template.tolerance:.0%})")
        except Exception as exc:  # noqa: BLE001 - report per class
            print(f"FAIL {name}: {exc}")
    print(f"GATE 5 STEP 1: {passed}/11 templates verified")
    return 0 if passed == 11 else 1


if __name__ == "__main__":
    raise SystemExit(main())
