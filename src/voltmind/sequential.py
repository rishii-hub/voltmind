"""Sequential model loader: at most one neural resident, ever.

On 8 GB RAM / 4 GB VRAM the LLM, embedding model, and cross-encoder
reranker must never be co-resident. This state machine makes that a
mechanical invariant instead of a convention:

- Acquiring a model evicts the current resident first.
- If eviction fails, the new model is NOT loaded (the old resident is
  still recorded, because we cannot prove it is gone).
- If loading fails, no resident is recorded.
- Re-acquiring the current resident is a no-op (mode-sticky sessions
  should not pay reload costs).

Load/evict are injected callables, so Gate 0 tests this with fakes and
later gates plug in Ollama (`keep_alive=0` + verified-empty `/api/ps`)
and ONNX sessions without changing the invariant.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

LoadFn = Callable[[], Any]
EvictFn = Callable[[Any], None]


@dataclass(frozen=True)
class Resident:
    name: str
    handle: Any
    loaded_at: float  # time.monotonic()


class SequentialLoader:
    def __init__(self) -> None:
        self._registry: dict[str, tuple[LoadFn, EvictFn]] = {}
        self._current: Resident | None = None
        self._lock = threading.RLock()
        # (event, name) in order; event is "load" or "evict".
        # Kept for telemetry/tests; bounded by caller discipline.
        self.events: list[tuple[str, str]] = []

    def register(self, name: str, load: LoadFn, evict: EvictFn) -> None:
        with self._lock:
            if name in self._registry:
                raise ValueError(f"model already registered: {name!r}")
            self._registry[name] = (load, evict)

    @property
    def current(self) -> Resident | None:
        with self._lock:
            return self._current

    def acquire(self, name: str) -> Any:
        """Make `name` the sole resident and return its handle."""
        with self._lock:
            if name not in self._registry:
                raise KeyError(f"unregistered model: {name!r}")
            if self._current is not None and self._current.name == name:
                return self._current.handle
            if self._current is not None:
                self._evict_current_locked()
            load, _ = self._registry[name]
            handle = load()  # on failure _current stays None; propagates
            self._current = Resident(
                name=name, handle=handle, loaded_at=time.monotonic()
            )
            self.events.append(("load", name))
            return handle

    def evict(self) -> None:
        """Evict the current resident, if any. No-op when empty."""
        with self._lock:
            if self._current is not None:
                self._evict_current_locked()

    def _evict_current_locked(self) -> None:
        assert self._current is not None
        _, evict = self._registry[self._current.name]
        # If evict() raises, _current is left untouched and the caller
        # must not load anything else: residency is unproven.
        evict(self._current.handle)
        self.events.append(("evict", self._current.name))
        self._current = None

    @contextmanager
    def resident(self, name: str) -> Iterator[Any]:
        """Acquire `name` for the block, then evict it on exit."""
        handle = self.acquire(name)
        try:
            yield handle
        finally:
            with self._lock:
                if self._current is not None and self._current.name == name:
                    self._evict_current_locked()
