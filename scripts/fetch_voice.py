"""Fetch tinyasr voice assets into data/voice/ (gitignored).

tinyasr (https://github.com/dkaraush/tinyasr, Apache 2.0) runs speech
recognition in the browser via WebAssembly: ~1 MB wasm plus a ~32 MB
INT4 model per language group. Assets are downloaded once, then voice
input works fully offline. English and Hindi/Marathi/Urdu models are
fetched; add more file names from the tinyasr repo models/ folder.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/dkaraush/tinyasr/main"
DEST = Path("data/voice")
FILES = {
    "web/index.html": "index.html",
    "web/tinyasr.wasm": "tinyasr.wasm",
    "web/tinyasr-relaxed.wasm": "tinyasr-relaxed.wasm",
    "web/tinyasr-mt.wasm": "tinyasr-mt.wasm",
    "web/tinyasr-mt-relaxed.wasm": "tinyasr-mt-relaxed.wasm",
    "models/en-ru-uk.tzf.gz": "models/en-ru-uk.tzf.gz",
    "models/hi-mr-ur.tzf.gz": "models/hi-mr-ur.tzf.gz",
    "models/silero_vad.onnx.gz": "models/silero_vad.onnx.gz",
    "models/tinylid.bin.gz": "models/tinylid.bin.gz",
    "LICENSE": "LICENSE-tinyasr",
}

BRIDGE = """
<script>
// VoltMind bridge: mirror the transcript to localStorage so the main
// tab can pick it up, and offer a one-click return.
setInterval(() => {
  const t = document.getElementById('out').innerText.trim();
  if (t && !t.startsWith('Transcript appears')) {
    try { localStorage.setItem('voltmind.voice', t); } catch {}
  }
}, 500);
const bar = document.querySelector('.bar');
const use = document.createElement('button');
use.textContent = 'Use in VoltMind';
use.onclick = () => window.close();
bar.appendChild(use);
</script>
"""


def main() -> int:
    for src, dst in FILES.items():
        out = DEST / dst
        if out.exists() and out.stat().st_size > 0:
            print(f"have {dst}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {src} ...", flush=True)
        urllib.request.urlretrieve(f"{BASE}/{src}", out)
        print(f"  {out.stat().st_size / 1e6:.1f} MB")
    page = DEST / "index.html"
    html = page.read_text(encoding="utf-8")
    if "voltmind.voice" not in html:
        html = html.replace('const BASE = "../models/";',
                            'const BASE = "models/";')
        html = html.replace("</body>", BRIDGE + "</body>")
        page.write_text(html, encoding="utf-8")
        print("patched index.html (models path + VoltMind bridge)")
    print("Voice assets ready. Restart the web UI and click Voice.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
