import pytest

from voltmind.ollama_client import EvictionTimeout, OllamaClient, OllamaError

MODEL = "qwen2.5:3b-instruct-q4_K_M"


class FakeOllama:
    """In-memory Ollama server state behind the transport interface."""

    def __init__(self, evict_after_polls=0):
        self.resident = {}  # name -> ps entry
        self.calls = []
        self.evict_after_polls = evict_after_polls
        self._polls_since_evict = None

    def transport(self, method, path, payload):
        self.calls.append((method, path, payload))
        if path == "/api/version":
            return {"version": "0.40.26"}
        if path == "/api/tags":
            return {"models": [{"name": MODEL}]}
        if path == "/api/ps":
            if self._polls_since_evict is not None:
                self._polls_since_evict += 1
                if self._polls_since_evict > self.evict_after_polls:
                    self.resident.clear()
                    self._polls_since_evict = None
            return {"models": list(self.resident.values())}
        if path == "/api/generate":
            model = payload["model"]
            if payload.get("keep_alive") == 0:
                self._polls_since_evict = 0
                return {"done": True}
            self.resident[model] = {
                "name": model,
                "size": 2_100_000_000,
                "size_vram": 2_050_000_000,
                "context_length": payload.get("options", {}).get("num_ctx", 4096),
                "expires_at": "2999-01-01T00:00:00Z",
            }
            return {"response": "KCL: currents sum to zero.", "eval_count": 8,
                    "eval_duration": 400_000_000}
        raise AssertionError(f"unexpected {method} {path}")


def make_client(fake):
    ticks = iter([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0] * 10)
    return OllamaClient(
        transport=fake.transport,
        clock=lambda: next(ticks),
        sleep=lambda s: None,
    )


def test_version_and_installed():
    client = make_client(FakeOllama())
    assert client.version() == "0.40.26"
    assert client.installed_models() == [MODEL]


def test_load_pins_and_verifies_residency():
    fake = FakeOllama()
    client = make_client(fake)
    running = client.load(MODEL, num_ctx=4096)
    assert running.name == MODEL
    assert running.context_length == 4096
    assert running.gpu_offload_fraction > 0.97
    load_call = fake.calls[-2]
    assert load_call[2]["keep_alive"] == -1


def test_generate_sends_frozen_options():
    fake = FakeOllama()
    client = make_client(fake)
    client.generate(MODEL, "hi", seed=42, temperature=0.0)
    payload = fake.calls[-1][2]
    assert payload["options"] == {
        "seed": 42, "temperature": 0.0, "num_ctx": 4096, "num_predict": 32,
    }
    assert payload["stream"] is False


def test_evict_verified_via_ps():
    fake = FakeOllama(evict_after_polls=2)
    client = make_client(fake)
    client.load(MODEL)
    elapsed = client.evict(MODEL, timeout_s=30.0)
    assert elapsed >= 0
    assert client.running_models() == []


def test_evict_timeout_is_hard_failure():
    fake = FakeOllama(evict_after_polls=10_000)  # never actually unloads
    client = make_client(fake)
    client.load(MODEL)
    with pytest.raises(EvictionTimeout):
        client.evict(MODEL, timeout_s=2.0)


def test_load_not_in_ps_raises():
    def transport(method, path, payload):
        if path == "/api/ps":
            return {"models": []}
        return {"done": True}

    client = OllamaClient(transport=transport)
    with pytest.raises(OllamaError):
        client.load(MODEL)


def test_server_error_raises():
    client = OllamaClient(
        transport=lambda m, p, payload: {"error": "model not found"}
    )
    with pytest.raises(OllamaError):
        client.load("nope:1b")
