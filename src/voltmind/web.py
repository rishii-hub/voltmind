"""Minimal local web UI (stdlib only, no framework).

    uv run --python 3.12 --extra rag --extra ui python -m voltmind.web
    -> http://127.0.0.1:8765

Binds localhost only. One prompt box; result shows designed values,
ngspice-verified metric with confidence label, schematic SVG inline,
and the netlist. The LLM stays resident between requests (warm);
eviction happens on shutdown.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from .confidence import label
from .eseries import bom, eng
from .ollama_client import OllamaClient
from .pipeline import solve_design
from .router import route
from .templates import TEMPLATES

MODEL = "qwen2.5:3b-instruct-q4_K_M"
HOST, PORT = "127.0.0.1", 8765

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>VoltMind</title>
<style>
body{font-family:system-ui,sans-serif;max-width:820px;margin:40px auto;
padding:0 16px;background:#0f1115;color:#e6e6e6}
h1{font-size:22px} .sub{color:#9aa3b2;margin-bottom:20px}
textarea{width:100%;height:70px;background:#171a21;color:#e6e6e6;
border:1px solid #2a2f3a;border-radius:8px;padding:10px;font-size:15px}
button{margin-top:10px;padding:9px 22px;border:0;border-radius:8px;
background:#f5a623;color:#111;font-weight:600;cursor:pointer}
.card{background:#171a21;border:1px solid #2a2f3a;border-radius:10px;
padding:16px;margin-top:18px}
.badge{display:inline-block;padding:2px 10px;border-radius:20px;
background:#14532d;color:#86efac;font-size:13px;font-weight:600}
.badge.bad{background:#5b1a1a;color:#fca5a5}
table{border-collapse:collapse} td{padding:3px 18px 3px 0}
pre{background:#0b0d10;padding:12px;border-radius:8px;overflow:auto;
font-size:13px;color:#c9d1d9}
svg{background:#fff;border-radius:8px;max-width:100%}
</style></head><body>
<h1>VoltMind</h1>
<div class="sub">Offline circuit design (Verified by ngspice) + textbook Q&amp;A (Cited).
The local model extracts intent; deterministic code does the math.</div>
<textarea id="prompt">Design an RC low-pass filter with cutoff frequency 1kHz</textarea>
<select id="mode"><option value="auto">Auto</option>
<option value="design">Design</option><option value="ask">Ask books</option>
</select>
<button onclick="go()">Go</button>
<div id="out"></div>
<script>
async function go(){
  const out=document.getElementById('out');
  out.innerHTML='<div class="card">Working (local model)...</div>';
  const r=await fetch('/prompt',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prompt:document.getElementById('prompt').value,mode:document.getElementById('mode').value})});
  const d=await r.json();
  const esc=t=>String(t).replace(/</g,'&lt;');
  if(d.kind==='ask'||d.kind==='clarify'){
    const cites=(d.citations||[]).map(c=>'<pre>['+esc(c.doc)+' p.'+c.page
      +'] verified='+c.verified+'\\n'+esc(c.quote)+'</pre>').join('');
    out.innerHTML='<div class="card"><span class="badge'
      +(d.confidence==='Cited'?'':' bad')+'">'+d.confidence+'</span> '
      +'<p>'+esc(d.answer)+'</p>'+cites+'</div>';return;}
  if(!d.passed){out.innerHTML='<div class="card"><span class="badge bad">'
    +'Unverified</span><pre>'+d.attempts.map(a=>'['+a.stage+'] '+a.detail)
    .join('\\n')+'</pre></div>';return;}
  const rows=Object.entries(d.params_display).map(([k,v])=>
    '<tr><td>'+k+'</td><td>'+v+'</td></tr>').join('');
  out.innerHTML='<div class="card"><span class="badge">'+d.confidence
    +'</span> <b>'+d.class+'</b> &nbsp; '+d.metric+' = '
    +Number(d.measured).toPrecision(6)+'<table>'+rows+'</table>'
    +'<b>BOM</b><pre>'+d.bom.join('\\n')+'</pre>'
    +(d.svg||'')+'<pre>'+d.deck.replace(/</g,'&lt;')+'</pre></div>';
}
</script></body></html>"""


def design_response(prompt: str, llm: Callable[[str], str],
                    runner=None) -> dict:
    kwargs = {"runner": runner} if runner is not None else {}
    result = solve_design(prompt, llm, **kwargs)
    attempts = [{"stage": a.stage, "detail": a.detail}
                for a in result.attempts]
    if not result.passed:
        return {"passed": False, "confidence": "Unverified",
                "attempts": attempts}
    spec = result.final_spec
    svg = None
    try:
        from .schematic import draw_svg
        svg = draw_svg(spec["class"], spec["params"]).decode()
    except Exception:  # noqa: BLE001 - schematic is best-effort in UI
        svg = None
    return {
        "passed": True,
        "confidence": label(sim_passed=True).value,
        "class": spec["class"],
        "params": spec["params"],
        "metric": TEMPLATES[spec["class"]].metric,
        "measured": result.measured,
        "deck": result.deck,
        "bom": bom(spec["class"], spec["params"]),
        "params_display": {
            k: eng(v, "ohm" if k.startswith("r") else
                   "F" if k == "c" else "V" if k in ("vin", "vcc", "vm", "vz")
                   else "")
            for k, v in spec["params"].items()},
        "svg": svg,
        "attempts": attempts,
    }


def ask_response(prompt: str, llm: Callable[[str], str],
                 evict_llm=None, index=None, embedder=None,
                 reranker=None) -> dict:
    from .study import ask_index
    result = ask_index(prompt, llm, index=index, embedder=embedder,
                       reranker=reranker, evict_llm=evict_llm)
    return {"kind": "ask", "answer": result.answer,
            "confidence": result.confidence,
            "citations": result.citations,
            "sources": [{"doc": h.chunk.doc, "page": h.chunk.page}
                        for h in result.hits]}


def prompt_response(prompt: str, llm: Callable[[str], str],
                    mode: str = "auto", evict_llm=None, **ask_kwargs) -> dict:
    if mode == "design":
        return {"kind": "design", **design_response(prompt, llm)}
    if mode == "ask":
        return ask_response(prompt, llm, evict_llm=evict_llm, **ask_kwargs)
    decision = route(prompt)
    if decision.kind == "design":
        return {"kind": "design", "route": decision.reason,
                **design_response(prompt, llm)}
    if decision.kind == "ask":
        return {**ask_response(prompt, llm, evict_llm=evict_llm,
                               **ask_kwargs),
                "route": decision.reason}
    return {"kind": "clarify", "confidence": "Unverified",
            "answer": "Design a circuit, or ask the books? "
                      "Add a target (e.g. '1kHz') or phrase it as a "
                      "question.", "citations": []}


def make_handler(llm: Callable[[str], str], evict_llm=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                prompt = str(payload.get("prompt", ""))[:2000]
                if self.path == "/ask":
                    data = ask_response(prompt, llm, evict_llm=evict_llm)
                elif self.path == "/prompt":
                    data = prompt_response(
                        prompt, llm,
                        mode=str(payload.get("mode", "auto")),
                        evict_llm=evict_llm)
                else:
                    data = design_response(prompt, llm)
            except Exception as exc:  # noqa: BLE001
                data = {"passed": False, "confidence": "Unverified",
                        "attempts": [{"stage": "sim", "detail": str(exc)}]}
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    client = OllamaClient()

    def llm(text: str) -> str:
        return client.generate(MODEL, text, seed=42, temperature=0.0,
                               num_ctx=4096, num_predict=256
                               ).get("response", "")

    server = ThreadingHTTPServer(
        (HOST, PORT),
        make_handler(llm, evict_llm=lambda: client.evict(MODEL)))
    print(f"VoltMind UI: http://{HOST}:{PORT}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        client.evict(MODEL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
