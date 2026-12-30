#!/usr/bin/env python3
"""Gate 5 step 2 eval: 11 prompts through the local LLM + repair loop.

    uv run --python 3.12 --extra rag python scripts/gate5_eval.py

Frozen seed 42, temperature 0. Pass = pass@4 >= 8/11.
Writes results/gate5_eval.csv (failure stage per attempt included).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.ollama_client import OllamaClient  # noqa: E402
from voltmind.pipeline import solve  # noqa: E402

MODEL = "qwen2.5:3b-instruct-q4_K_M"
SEED = 42
TEMPERATURE = 0.0

# (class, prompt, target metric value, tolerance)
CASES = [
    ("voltage_divider",
     "A voltage divider from 10V using two 10kohm resistors; "
     "output should be 5V.", 5.0, 0.05),
    ("rc_lpf",
     "An RC low-pass filter with R=10kohm and C=100nF; "
     "cutoff about 159Hz.", 159.15, 0.1),
    ("rc_hpf",
     "An RC high-pass filter with R=10kohm and C=100nF; "
     "cutoff about 159Hz.", 159.15, 0.1),
    ("inverting_opamp",
     "An inverting op-amp amplifier with gain magnitude 10 "
     "using Rin=10kohm and Rf=100kohm.", 10.0, 0.1),
    ("noninverting_opamp",
     "A non-inverting op-amp amplifier with gain 10 "
     "using R1=10kohm and Rf=90kohm.", 10.0, 0.1),
    ("opamp_integrator",
     "An op-amp integrator with R=10kohm and C=100nF.", 1.0, 0.15),
    ("ce_bjt",
     "A common-emitter BJT amplifier on 12V with Rc=4.7kohm "
     "and Re=470ohm, voltage gain about 6.7.", 6.66, 0.35),
    ("half_wave_rectifier",
     "A half-wave rectifier, 10V peak 50Hz input, 10kohm load, "
     "100uF filter capacitor, DC output about 9.3V.", 9.3, 0.15),
    ("full_wave_rectifier",
     "A full-wave bridge rectifier, 10V peak 50Hz input, 10kohm load, "
     "100uF filter capacitor, DC output about 8.6V.", 8.6, 0.15),
    ("zener_regulator",
     "A zener regulator: 12V input, 5.1V zener, 470ohm series "
     "resistor, 10kohm load.", 5.1, 0.1),
    ("astable_555",
     "An astable 555 timer on 5V with RA=1kohm, RB=10kohm, "
     "C=100nF, frequency about 686Hz.", 685.7, 0.15),
]


def main() -> int:
    client = OllamaClient()

    def llm(prompt: str) -> str:
        resp = client.generate(MODEL, prompt, seed=SEED,
                               temperature=TEMPERATURE, num_ctx=4096,
                               num_predict=256)
        return resp.get("response", "")

    rows = []
    pass1 = pass4 = 0
    for class_name, prompt, target, tol in CASES:
        result = solve(prompt, llm, target=target, tolerance=tol)
        pass1 += result.pass_at_1
        pass4 += result.passed
        stages = ">".join(a.stage for a in result.attempts)
        print(f"{'PASS' if result.passed else 'FAIL'} {class_name}: "
              f"attempts={len(result.attempts)} stages={stages} "
              f"measured={result.measured} target={target} "
              f"({result.seconds:.1f}s)")
        for a in result.attempts:
            if a.stage != "ok":
                print(f"    attempt {a.index} [{a.stage}] {a.detail[:200]}")
        rows.append({
            "class": class_name, "prompt": prompt, "target": target,
            "pass_at_1": int(result.pass_at_1),
            "pass_at_4": int(result.passed),
            "attempts": len(result.attempts), "stages": stages,
            "measured": result.measured, "seconds": round(result.seconds, 2),
            "model": MODEL, "seed": SEED, "temperature": TEMPERATURE,
        })

    out = Path("results/gate5_eval.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"pass@1 {pass1}/11, pass@4 {pass4}/11 (threshold 8/11)")
    print(f"GATE 5: {'PASS' if pass4 >= 8 else 'FAIL'}  (csv: {out})")
    client.evict(MODEL)
    return 0 if pass4 >= 8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
