"""Minimal Ollama HTTP client with verified eviction (Gate 0 step 2).

Stdlib only. The one non-negotiable behavior: eviction is not assumed
from a successful `keep_alive: 0` request — it is verified by polling
`/api/ps` until the model is absent, and a timeout is a hard failure.
On 4 GB VRAM, loading the next resident on an unproven eviction is how
you get an OOM that looks like a model bug.

Transport is injectable so tests run against a fake server state.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# (method, path, payload) -> parsed JSON dict
Transport = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


class OllamaError(RuntimeError):
    pass


class EvictionTimeout(OllamaError):
    """Model still resident after keep_alive=0 + polling window."""


@dataclass(frozen=True)
class RunningModel:
    name: str
    size_bytes: int
    size_vram_bytes: int
    context_length: int | None
    expires_at: str | None

    @property
    def gpu_offload_fraction(self) -> float:
        if self.size_bytes <= 0:
            return 0.0
        return self.size_vram_bytes / self.size_bytes


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        transport: Transport | None = None,
        request_timeout_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_timeout_s = request_timeout_s
        self._transport = transport or self._urllib_transport
        self._clock = clock
        self._sleep = sleep

    # -- transport -----------------------------------------------------
    def _urllib_transport(
        self, method: str, path: str, payload: dict[str, Any] | None
    ) -> dict[str, Any]:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.request_timeout_s
            ) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Ollama unreachable at {self.base_url}{path}: {exc}. "
                "Is the Ollama service running?"
            ) from exc
        return json.loads(body) if body.strip() else {}

    def _call(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        result = self._transport(method, path, payload)
        if isinstance(result, dict) and result.get("error"):
            raise OllamaError(f"Ollama {method} {path} error: {result['error']}")
        return result

    # -- queries -------------------------------------------------------
    def version(self) -> str:
        return str(self._call("GET", "/api/version").get("version", "unknown"))

    def installed_models(self) -> list[str]:
        data = self._call("GET", "/api/tags")
        return [str(m.get("name", "")) for m in data.get("models", [])]

    def running_models(self) -> list[RunningModel]:
        data = self._call("GET", "/api/ps")
        models = []
        for m in data.get("models", []):
            models.append(
                RunningModel(
                    name=str(m.get("name", "")),
                    size_bytes=int(m.get("size", 0)),
                    size_vram_bytes=int(m.get("size_vram", 0)),
                    context_length=m.get("context_length"),
                    expires_at=m.get("expires_at"),
                )
            )
        return models

    def is_resident(self, model: str) -> bool:
        return any(m.name == model for m in self.running_models())

    # -- lifecycle -----------------------------------------------------
    def load(self, model: str, num_ctx: int = 4096) -> RunningModel:
        """Preload and pin resident (keep_alive=-1), then verify via /api/ps."""
        self._call(
            "POST",
            "/api/generate",
            {"model": model, "keep_alive": -1, "options": {"num_ctx": num_ctx}},
        )
        for running in self.running_models():
            if running.name == model:
                return running
        raise OllamaError(
            f"load of {model!r} reported success but model is absent from /api/ps"
        )

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        seed: int = 42,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        num_predict: int = 32,
        keep_alive: int = -1,
    ) -> dict[str, Any]:
        return self._call(
            "POST",
            "/api/generate",
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {
                    "seed": seed,
                    "temperature": temperature,
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                },
            },
        )

    def evict(
        self, model: str, timeout_s: float = 30.0, poll_s: float = 0.5
    ) -> float:
        """Unload `model` and verify absence from /api/ps.

        Returns seconds until verified empty. Raises EvictionTimeout if
        the model is still resident after `timeout_s`.
        """
        start = self._clock()
        self._call(
            "POST", "/api/generate", {"model": model, "keep_alive": 0}
        )
        while True:
            if not self.is_resident(model):
                return self._clock() - start
            if self._clock() - start >= timeout_s:
                raise EvictionTimeout(
                    f"{model!r} still resident {timeout_s:.0f}s after "
                    "keep_alive=0; refusing to treat eviction as proven"
                )
            self._sleep(poll_s)
