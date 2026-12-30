#!/usr/bin/env python3
"""Gate 0 environment probe: report, install nothing, download nothing.

Run on the target machine (HP Victus, 8 GB RAM, RTX 3050 Laptop 4 GB):

    uv run --python 3.12 python scripts/probe_env.py
    uv run --python 3.12 python scripts/probe_env.py --json

Expected on the baseline machine: ~8 GiB RAM total, one GPU with
~4096 MiB VRAM. If either number disagrees, stop and re-baseline
before downloading any model.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.memory import format_bytes, query_gpu_memory, system_memory  # noqa: E402


def tool_version(name: str) -> dict[str, object]:
    path = shutil.which(name)
    if path is None:
        return {"found": False, "path": None, "version": None}
    version = None
    for flag in ("--version", "-v", "version"):
        try:
            proc = subprocess.run(
                [path, flag], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            break
        out = (proc.stdout or proc.stderr).strip().splitlines()
        if out:
            version = out[0].strip()
            break
    return {"found": True, "path": path, "version": version}


def probe() -> dict[str, object]:
    mem = system_memory()
    gpus = query_gpu_memory()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ram_total_bytes": mem.total_bytes,
        "ram_available_bytes": mem.available_bytes,
        "gpus": [
            {
                "name": g.name,
                "total_mib": g.total_mib,
                "used_mib": g.used_mib,
                "free_mib": g.free_mib,
            }
            for g in gpus
        ],
        "tools": {name: tool_version(name) for name in ("ollama", "ngspice")},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()

    data = probe()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    print(f"Python:   {data['python']}")
    print(f"Platform: {data['platform']}")
    print(
        f"RAM:      {format_bytes(data['ram_total_bytes'])} total, "
        f"{format_bytes(data['ram_available_bytes'])} available"
    )
    if data["gpus"]:
        for gpu in data["gpus"]:  # type: ignore[union-attr]
            print(
                f"GPU:      {gpu['name']} — {gpu['total_mib']} MiB total, "
                f"{gpu['used_mib']} MiB used, {gpu['free_mib']} MiB free"
            )
    else:
        print("GPU:      NOT FOUND (nvidia-smi missing or failed)")
    for name, info in data["tools"].items():  # type: ignore[union-attr]
        if info["found"]:
            print(f"{name}:   {info['path']} ({info['version'] or 'version unknown'})")
        else:
            print(f"{name}:   NOT FOUND on PATH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
