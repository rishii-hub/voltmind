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
import mimetypes
from pathlib import Path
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
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VoltMind</title>
<style>
:root{--bg:#141415;--card:#19191b;--raised:#232325;--text:#ededed;
--secondary:#a1a1a6;--muted:#85858b;--hairline:rgba(237,237,237,.08);
--accent:#e8a33d;--good:#4cc38a;--bad:#e5484d;--cite:#7aa7d9}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
max-width:840px;margin:0 auto;padding:48px 24px 64px;background:var(--bg);
color:var(--text);line-height:1.55;font-size:15px}
.mono{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace}
header{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap}
h1{font-size:20px;font-weight:500;margin:0}
h1 .dot{color:var(--accent)}
.meta{color:var(--muted);font-size:13px}
.sub{color:var(--secondary);margin:12px 0 24px;max-width:36rem}
textarea{width:100%;min-height:80px;background:var(--card);color:var(--text);
border:1px solid var(--hairline);border-radius:12px;padding:16px;
font-size:16px;font-family:inherit;resize:vertical;line-height:1.5}
textarea:focus{outline:none;border-color:var(--muted)}
.row{display:flex;gap:12px;align-items:center;margin-top:12px;flex-wrap:wrap}
select{background:var(--raised);color:var(--text);
border:1px solid var(--hairline);border-radius:8px;padding:0 12px;
height:40px;font-size:14px;font-family:inherit}
button.primary{height:40px;padding:0 24px;border:0;border-radius:8px;
background:#ededed;color:#141415;font-weight:500;font-size:14px;
font-family:inherit;cursor:pointer;
box-shadow:inset 0 1px 0 rgba(255,255,255,.12)}
button.primary:disabled{opacity:.5;cursor:wait}
.seg{display:inline-flex;border:1px solid var(--hairline);
border-radius:8px;overflow:hidden}
.seg button{background:var(--card);color:var(--secondary);border:0;
height:40px;padding:0 16px;font-size:14px;font-family:inherit;cursor:pointer}
.seg button.on{background:var(--raised);color:var(--text)}
.steps{margin:16px 0;padding-left:20px;color:var(--secondary)}
.steps li{margin:6px 0}
.answer{white-space:pre-line}
.keycap{font-family:ui-monospace,Consolas,monospace;font-size:12px;
color:var(--muted);border:1px solid var(--hairline);border-radius:4px;
padding:2px 6px;background:var(--card)}
.examples{margin-top:20px;display:flex;flex-direction:column;gap:4px}
.examples button{background:none;border:0;color:var(--secondary);
text-align:left;font-size:14px;font-family:inherit;padding:6px 0;
cursor:pointer}
.examples button:hover{color:var(--accent)}
.card{background:var(--card);border:1px solid var(--hairline);
border-radius:16px;padding:24px;margin-top:24px}
.status{font-family:ui-monospace,Consolas,monospace;font-size:13px;
color:var(--secondary)}
.status .dot{display:inline-block;width:8px;height:8px;border-radius:50%;
margin-right:8px;background:var(--good)}
.status.cited .dot{background:var(--cite)}
.status.bad .dot{background:var(--bad)}
.figure{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;
font-size:32px;font-weight:500;margin:16px 0 4px;
font-variant-numeric:tabular-nums}
.figure .unit{font-size:16px;color:var(--secondary)}
.caption{color:var(--muted);font-size:13px}
table{border-collapse:collapse;margin:16px 0;
font-variant-numeric:tabular-nums;min-width:280px}
td{padding:8px 32px 8px 0;border-bottom:1px solid var(--hairline)}
td:first-child{color:var(--secondary);
font-family:ui-monospace,Consolas,monospace;font-size:13px}
h3{font-size:14px;font-weight:500;color:var(--secondary);
margin:24px 0 8px}
pre{background:#0f0f10;border:1px solid var(--hairline);padding:16px;
border-radius:8px;overflow:auto;font-size:13px;color:var(--secondary);
line-height:1.6;font-family:ui-monospace,Consolas,monospace}
.svgwrap{background:#f7f4ee;border-radius:8px;padding:24px;text-align:center}
.svgwrap svg{max-width:100%;height:auto}
.answer{font-size:16px;margin:16px 0}
.cite{border-left:2px solid var(--cite);padding:4px 0 4px 16px;margin:16px 0}
.cite .src{font-size:13px;color:var(--cite);
font-family:ui-monospace,Consolas,monospace}
.cite .quote{color:var(--secondary);margin-top:4px}
details{margin-top:20px}
summary{cursor:pointer;color:var(--muted);font-size:13px}
.working{color:var(--secondary)}
.working .dot{display:inline-block;width:8px;height:8px;border-radius:50%;
background:var(--accent);margin-right:8px;animation:pulse 1.2s ease-in-out infinite}
@keyframes pulse{50%{opacity:.25}}
</style></head><body>
<header><h1>VoltMind<span class="dot">.</span></h1>
<span class="meta mono">16 circuit classes · offline · ngspice-verified</span>
</header>
<p class="sub">Design a circuit and get values measured by simulation, or
ask your textbooks and get an answer cited to the page. The model extracts
intent, deterministic code does the math.</p>
<textarea id="prompt">Design an RC low-pass filter with cutoff frequency 1kHz</textarea>
<div class="row">
<select id="mode"><option value="auto">Auto</option>
<option value="design">Design</option><option value="ask">Ask books</option>
</select>
<button class="primary" id="go" onclick="go()">Run</button>
<button id="voice" onclick="voice()">Voice</button>
<span class="seg" role="group" aria-label="Answer style">
<button id="style-steps" class="on" onclick="setStyle('steps')">Step by step</button>
<button id="style-answer" onclick="setStyle('answer')">Just the answer</button>
</span>
<span class="keycap">Enter</span>
</div>
<div class="examples">
<button onclick="ex(this)">Design an astable 555 timer at 2kHz on 5V</button>
<button onclick="ex(this)">Design a Schmitt trigger with 2V hysteresis and 10V saturation</button>
<button onclick="ex(this)">How does a zener diode regulate voltage?</button>
<button onclick="ex(this)">What is Thevenin's theorem?</button>
</div>
<div id="out"></div>
<script>
let style='steps';
function setStyle(s){style=s;
  document.getElementById('style-steps').classList.toggle('on',s==='steps');
  document.getElementById('style-answer').classList.toggle('on',s==='answer');}
function ex(el){document.getElementById('prompt').value=el.textContent;go();}
const esc=t=>String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;');
const pretty=t=>esc(t).replace(/kohm/g,'kΩ').replace(/Mohm/g,'MΩ')
  .replace(/ohm/g,'Ω').replace(/uF/g,'µF');
function voice(){
  try{localStorage.removeItem('voltmind.voice')}catch(e){}
  window.open('/voice/','voltmind-voice-'+Date.now(),'width=760,height=640');
}
window.addEventListener('focus',()=>{
  try{
    const t=localStorage.getItem('voltmind.voice');
    if(t){document.getElementById('prompt').value=t;
      localStorage.removeItem('voltmind.voice');}
  }catch(e){}
});
async function go(){
  const out=document.getElementById('out');
  const btn=document.getElementById('go');
  btn.disabled=true;
  out.innerHTML='<div class="card working"><span class="dot"></span>'
    +'Working locally, usually a few seconds.</div>';
  try{
  const r=await fetch('/prompt',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prompt:document.getElementById('prompt').value,
      mode:document.getElementById('mode').value,style:style})});
  const d=await r.json();
  if(d.kind==='ask'||d.kind==='clarify'){
    const cites=(d.citations||[]).map(c=>'<div class="cite"><div class="src">'
      +esc(c.doc)+' · p.'+c.page+' · '+(c.verified?'quote verified':'quote not verified')
      +'</div><div class="quote">'+esc(c.quote)+'</div></div>').join('');
    out.innerHTML='<div class="card"><div class="status'
      +(d.confidence==='Cited'?' cited':' bad')+'"><span class="dot"></span>'
      +d.confidence+'</div><p class="answer">'+esc(d.answer)+'</p>'
      +cites+'</div>';return;}
  if(!d.passed){out.innerHTML='<div class="card"><div class="status bad">'
    +'<span class="dot"></span>Unverified</div><pre>'
    +esc(d.attempts.map(a=>'['+a.stage+'] '+a.detail).join('\\n'))
    +'</pre></div>';return;}
  const rows=Object.entries(d.params_display).map(([k,v])=>
    '<tr><td>'+esc(k)+'</td><td>'+pretty(v)+'</td></tr>').join('');
  const units={fc:'Hz',frequency:'Hz',gain:'',gain_at_159hz:'',
    vout:'V',vdc:'V',hysteresis:'V'};
  const metric=d.metric.replace(/_/g,' ');
  out.innerHTML='<div class="card"><div class="status"><span class="dot">'
    +'</span>Verified · '+esc(d.class.replace(/_/g,' '))+'</div>'
    +'<div class="figure">'+esc(metric)+' '
    +Number(d.measured).toPrecision(5)+' <span class="unit">'+(units[d.metric]||'')+'</span></div>'
    +'<div class="caption">Measured by ngspice with purchasable E-series parts</div>'
    +'<table>'+rows+'</table>'
    +((d.steps&&d.steps.length)?'<h3>Solution</h3><ol class="steps">'
      +d.steps.map(s=>'<li>'+pretty(s)+'</li>').join('')+'</ol>':'')
    +(d.style==='answer'?'':'<h3>Bill of materials</h3><pre>'
      +pretty(d.bom.join('\\n'))+'</pre>'
      +(d.svg?'<h3>Schematic</h3><div class="svgwrap">'+d.svg+'</div>':''))
    +'<details><summary>SPICE netlist</summary><pre>'
    +esc(d.deck)+'</pre></details></div>';
  }catch(e){
    out.innerHTML='<div class="card"><div class="status bad">'
      +'<span class="dot"></span>Error</div><p class="answer">'
      +esc(e.message)+'</p></div>';
  }finally{btn.disabled=false;}
}
document.getElementById('prompt').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();go();}});
</script></body></html>"""




def _solution_steps(spec: dict, measured: float) -> list[str]:
    from .explain import explain
    steps = explain(spec["class"], spec.get("target", measured),
                    spec["params"])
    metric = TEMPLATES[spec["class"]].metric.replace("_", " ")
    steps.append(
        f"Verified in ngspice with the E-series parts above: "
        f"{metric} measured {measured:.5g}")
    return steps


def design_response(prompt: str, llm: Callable[[str], str],
                    runner=None, style: str = "steps") -> dict:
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
        "style": style,
        "steps": _solution_steps(spec, result.measured)
        if style == "steps" else [],
    }


def ask_response(prompt: str, llm: Callable[[str], str],
                 evict_llm=None, index=None, embedder=None,
                 reranker=None, style: str = "steps") -> dict:
    from .study import ask_index
    result = ask_index(prompt, llm, index=index, embedder=embedder,
                       reranker=reranker, evict_llm=evict_llm, style=style)
    return {"kind": "ask", "style": style, "answer": result.answer,
            "confidence": result.confidence,
            "citations": result.citations,
            "sources": [{"doc": h.chunk.doc, "page": h.chunk.page}
                        for h in result.hits]}


def prompt_response(prompt: str, llm: Callable[[str], str],
                    mode: str = "auto", style: str = "steps",
                    evict_llm=None, **ask_kwargs) -> dict:
    if style not in ("steps", "answer"):
        style = "steps"
    if mode == "design":
        return {"kind": "design",
                **design_response(prompt, llm, style=style)}
    if mode == "ask":
        return ask_response(prompt, llm, evict_llm=evict_llm,
                            style=style, **ask_kwargs)
    decision = route(prompt)
    if decision.kind == "design":
        return {"kind": "design", "route": decision.reason,
                **design_response(prompt, llm, style=style)}
    if decision.kind == "ask":
        return {**ask_response(prompt, llm, evict_llm=evict_llm,
                               style=style, **ask_kwargs),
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
            if self.path == "/voice":
                # trailing slash so the page's relative wasm/model
                # fetches resolve under /voice/
                self.send_response(302)
                self.send_header("Location", "/voice/")
                self.end_headers()
                return
            if self.path.startswith("/voice/"):
                return self._voice()
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _voice(self):
            root = Path("data/voice").resolve()
            rel = self.path[len("/voice/"):] or "index.html"
            target = (root / rel).resolve()
            if root not in target.parents and target != root:
                self.send_error(403)
                return
            if not target.is_file():
                body = (b"Voice assets not downloaded yet. Run: "
                        b"uv run --python 3.12 python "
                        b"scripts/fetch_voice.py")
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = target.read_bytes()
            ctype = (mimetypes.guess_type(target.name)[0]
                     or "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            # WASM threads need cross-origin isolation
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy",
                             "require-corp")
            if target.suffix in (".wasm", ".gz"):
                self.send_header("Cache-Control",
                                 "public, max-age=31536000, immutable")
            else:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser cancelled a big model download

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
                        style=str(payload.get("style", "steps")),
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
                               num_ctx=4096, num_predict=192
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
