"""VoltMind demo Space.

Design mode runs the real deterministic pipeline: inverse designer ->
E-series snapping -> template netlist -> sanitizer + linter -> ngspice
simulation (when the binary is present) -> Verified metric.
No LLM is needed for preset prompts; the class/target are parsed
deterministically. Ask mode is BM25 over bundled open-license textbook
chunks with verbatim quote display (no generation, so nothing invented).

The full product runs offline with a local 3B model for free-form
prompts: https://github.com/rishii-hub/voltmind
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import gradio as gr

from voltmind import designer, eseries, explain, templates
from voltmind.ngspice_runner import find_ngspice, run_netlist
from voltmind.rag import Index, Chunk
from voltmind.schematic import draw_svg

PRESETS = {
    "555 timer at 2 kHz on 5 V": ("astable_555", 2000.0, {"vcc": 5.0}),
    "RC low-pass filter, cutoff 1 kHz": ("rc_lpf", 1000.0, {}),
    "Sallen-Key low-pass, cutoff 1 kHz": ("sallen_key_lpf", 1000.0, {}),
    "Inverting op-amp, gain 20": ("inverting_opamp", 20.0, {}),
    "Voltage divider, 12 V to 3 V": ("voltage_divider", 3.0, {"vin": 12.0}),
    "Zener regulator, 9.1 V from 15 V": ("zener_regulator", 9.1, {"vin": 15.0}),
    "CE amplifier, gain about 10 on 12 V": ("ce_bjt", 10.0, {"vcc": 12.0}),
    "Schmitt trigger, hysteresis 2 V": ("schmitt_trigger", 2.0, {"vsat": 10.0}),
}



def design(preset: str):
    class_name, target, knowns = PRESETS[preset]
    params = designer.design(class_name, target, knowns)
    params = eseries.snap_params(class_name, params)
    deck = templates.build_netlist(class_name, params)
    template = templates.TEMPLATES[class_name]
    expected = template.expected(params)
    measured, label = None, "theory (ngspice unavailable in demo)"
    if find_ngspice() or shutil.which("ngspice"):
        result = run_netlist(deck)
        if result.returncode == 0:
            measured = template.measure(result.stdout, params)
            label = "Verified: ngspice simulation"
    value = measured if measured is not None else expected
    steps = explain.explain(class_name, target, params)
    bom = "\n".join(f"- {line}" for line in eseries.bom(class_name, params))
    svg = draw_svg(class_name, params).decode('utf-8', 'replace')
    summary = (
        f"## {template.metric} = {value:.4g}  [{label}]\n"
        f"Target {target:g}. Values snapped to E-series parts before simulation.\n\n"
        + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        + f"\n\n**Bill of materials**\n{bom}"
    )
    return summary, svg, deck


_index = None


def _get_index():
    global _index
    if _index is None:
        path = os.path.join(os.path.dirname(__file__), "chunks.jsonl")
        chunks = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                chunks.append(Chunk(d["doc"], d["page"], d["text"], []))
        _index = Index(chunks)
    return _index


def ask(question: str):
    hits = _get_index().search(question, None, top_k=3)
    if not hits or hits[0].score <= 0:
        return "Not in the indexed text. The demo bundles two open-license Kuphaldt volumes; the full product indexes your own PDFs."
    out = []
    for hit in hits:
        out.append(
            f"**{hit.chunk.doc} · p.{hit.chunk.page}**\n\n> {hit.chunk.text[:600]}"
        )
    return "\n\n---\n\n".join(out)


with gr.Blocks(title="VoltMind demo") as demo:
    gr.Markdown(
        "# VoltMind — electronics answers you can check\n"
        "Design mode runs the real deterministic pipeline (designer → E-series "
        "snapping → ngspice verification). Ask mode searches open-license "
        "textbooks and shows the verbatim passage. The full product runs "
        "offline on an 8 GB laptop with a local 3B model for free-form prompts: "
        "[github.com/rishii-hub/voltmind](https://github.com/rishii-hub/voltmind)"
    )
    with gr.Tab("Design a circuit"):
        preset = gr.Dropdown(list(PRESETS), value=list(PRESETS)[0], label="Preset")
        go = gr.Button("Design and verify", variant="primary")
        summary = gr.Markdown()
        svg = gr.HTML()
        deck = gr.Code(label="Generated SPICE netlist", language=None)
        go.click(design, preset, [summary, svg, deck])
    with gr.Tab("Ask the textbook"):
        q = gr.Textbox(label="Question", value="How does a zener diode regulate voltage?")
        ask_btn = gr.Button("Search", variant="primary")
        answer = gr.Markdown()
        ask_btn.click(ask, q, answer)

if __name__ == "__main__":
    demo.launch()
