"""Memory telemetry for Gate 0: peak system RSS and peak GPU VRAM.

Design notes for the 8 GB RAM / 4 GB VRAM baseline:
- RSS covers this process plus its children (the PDF parser and ngspice
  run as child processes, so parent-only RSS would lie).
- VRAM comes from `nvidia-smi` CSV output. Parsing is a pure function so
  it is unit-testable on machines without a GPU.
- psutil is the only runtime dependency. If it is unavailable we fall
  back to /proc on Linux so the probe still says something useful;
  on Windows psutil is required for RSS.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

try:
    import psutil
except ImportError:  # pragma: no cover - exercised only without psutil
    psutil = None  # type: ignore[assignment]

NVIDIA_SMI_QUERY = (
    "nvidia-smi",
    "--query-gpu=name,memory.total,memory.used,memory.free",
    "--format=csv,noheader,nounits",
)


@dataclass(frozen=True)
class GpuMemory:
    name: str
    total_mib: int
    used_mib: int
    free_mib: int


def parse_nvidia_smi_csv(text: str) -> list[GpuMemory]:
    """Parse `nvidia-smi --format=csv,noheader,nounits` output.

    Raises ValueError on a malformed line instead of guessing: a wrong
    VRAM number silently passing a memory gate is worse than a crash.
    """
    gpus: list[GpuMemory] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            raise ValueError(f"malformed nvidia-smi line: {line!r}")
        name, total, used, free = parts
        try:
            gpus.append(
                GpuMemory(
                    name=name,
                    total_mib=int(total),
                    used_mib=int(used),
                    free_mib=int(free),
                )
            )
        except ValueError as exc:
            raise ValueError(f"non-numeric VRAM in nvidia-smi line: {line!r}") from exc
    return gpus


def query_gpu_memory(timeout_s: float = 10.0) -> list[GpuMemory]:
    """Return per-GPU memory, or [] if nvidia-smi is missing/fails."""
    try:
        proc = subprocess.run(
            NVIDIA_SMI_QUERY,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    return parse_nvidia_smi_csv(proc.stdout)


def process_rss_bytes(pid: int | None = None, include_children: bool = True) -> int:
    """Resident set size of a process (default: this one) plus children."""
    pid = os.getpid() if pid is None else pid
    if psutil is not None:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        if include_children:
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
        return total
    return _rss_from_proc(pid)


def rss_bytes_for_process_names(names: tuple[str, ...]) -> int:
    """Total RSS of all processes whose name starts with any of `names`.

    Needed because Ollama runs as a separate service, not a child of
    this process — parent+children RSS alone would miss the model
    runner entirely and under-report Gate 0 memory.
    """
    if psutil is None:
        raise RuntimeError("psutil is required for per-process RSS")
    wanted = tuple(n.lower() for n in names)
    total = 0
    seen: set[int] = set()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info["name"] or "").lower()
            if not name.startswith(wanted):
                continue
            for p in [proc, *proc.children(recursive=True)]:
                if p.pid in seen:
                    continue
                seen.add(p.pid)
                try:
                    total += p.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def _rss_from_proc(pid: int) -> int:
    """Linux fallback when psutil is unavailable (current process only)."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024  # KiB -> bytes
    except (FileNotFoundError, ValueError, IndexError):
        pass
    raise RuntimeError(
        "psutil is required for RSS measurement on this platform; "
        "install project dependencies (uv sync)"
    )


@dataclass(frozen=True)
class SystemMemory:
    total_bytes: int
    available_bytes: int


def system_memory() -> SystemMemory:
    if psutil is not None:
        vm = psutil.virtual_memory()
        return SystemMemory(total_bytes=vm.total, available_bytes=vm.available)
    info: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                info[key] = int(rest.split()[0]) * 1024
    return SystemMemory(
        total_bytes=info["MemTotal"], available_bytes=info["MemAvailable"]
    )


@dataclass
class PeakTracker:
    """Tracks peak RSS (bytes) and peak VRAM used (MiB) across samples."""

    peak_rss_bytes: int = 0
    peak_vram_used_mib: int = 0
    samples: int = 0

    def observe(self, rss_bytes: int, vram_used_mib: int | None = None) -> None:
        if rss_bytes < 0:
            raise ValueError("rss_bytes must be >= 0")
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss_bytes)
        if vram_used_mib is not None:
            if vram_used_mib < 0:
                raise ValueError("vram_used_mib must be >= 0")
            self.peak_vram_used_mib = max(self.peak_vram_used_mib, vram_used_mib)
        self.samples += 1

    def reset(self) -> None:
        self.peak_rss_bytes = 0
        self.peak_vram_used_mib = 0
        self.samples = 0

    def summary(self) -> dict[str, int]:
        return {
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_vram_used_mib": self.peak_vram_used_mib,
            "samples": self.samples,
        }


@dataclass
class MemoryMonitor:
    """Samples RSS + VRAM on demand and keeps running peaks."""

    tracker: PeakTracker = field(default_factory=PeakTracker)

    def sample(self) -> dict[str, object]:
        rss = process_rss_bytes()
        gpus = query_gpu_memory()
        vram_used = sum(g.used_mib for g in gpus) if gpus else None
        self.tracker.observe(rss, vram_used)
        return {
            "rss_bytes": rss,
            "gpus": [
                {
                    "name": g.name,
                    "total_mib": g.total_mib,
                    "used_mib": g.used_mib,
                    "free_mib": g.free_mib,
                }
                for g in gpus
            ],
            **self.tracker.summary(),
        }


def format_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n = n / 1024  # type: ignore[assignment]
    return f"{n:.1f} GiB"
