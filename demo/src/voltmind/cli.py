"""VoltMind CLI: design a circuit from a natural-language prompt.

    uv run --python 3.12 --extra rag --extra ui python -m voltmind.cli \
        "Design an RC low-pass filter with cutoff 1kHz"

Prints the designed values, the ngspice-verified metric with its
confidence label, and writes schematic SVG + netlist to results/.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .confidence import label
from .eseries import bom, eng
from .ollama_client import OllamaClient
from .pipeline import solve_design
from .templates import TEMPLATES

MODEL = "qwen2.5:3b-instruct-q4_K_M"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    prompt = " ".join(args)
    client = OllamaClient()

    def llm(text: str) -> str:
        return client.generate(MODEL, text, seed=42, temperature=0.0,
                               num_ctx=4096, num_predict=256
                               ).get("response", "")

    result = solve_design(prompt, llm)
    for attempt in result.attempts:
        print(f"[{attempt.stage}] {attempt.detail}")
    if not result.passed:
        print("Confidence: Unverified (design did not verify)")
        client.evict(MODEL)
        return 1

    spec = result.final_spec
    template = TEMPLATES[spec["class"]]
    print(f"\nClass: {spec['class']}")
    for name, value in spec["params"].items():
        unit = ("ohm" if name.startswith("r") else
                "F" if name == "c" else
                "V" if name in ("vin", "vcc", "vm", "vz") else "")
        print(f"  {name} = {eng(value, unit)}")
    print("BOM:")
    for line in bom(spec["class"], spec["params"]):
        print(f"  {line}")
    print(f"{template.metric} = {result.measured:.6g} "
          f"[{label(sim_passed=True).value}: ngspice simulation]")

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    deck_path = out_dir / f"{spec['class']}.cir"
    deck_path.write_text(result.deck)
    print(f"netlist: {deck_path}")
    try:
        from .schematic import draw_svg
        svg_path = out_dir / f"{spec['class']}.svg"
        svg_path.write_bytes(draw_svg(spec["class"], spec["params"]))
        print(f"schematic: {svg_path}")
    except ImportError:
        print("schematic: skipped (install the `ui` extra for schemdraw)")
    client.evict(MODEL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
