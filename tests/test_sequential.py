import pytest

from voltmind.sequential import SequentialLoader

MODELS = ("llm", "embeddings", "reranker")


def make_loader(fail_load=(), fail_evict=()):
    """Loader with fake residents that record co-residency violations."""
    loader = SequentialLoader()
    resident_now: set[str] = set()
    violations: list[str] = []

    for name in MODELS:

        def load(name=name):
            if name in fail_load:
                raise RuntimeError(f"load failed: {name}")
            if resident_now:
                violations.append(f"{name} loaded while {resident_now} resident")
            resident_now.add(name)
            return f"handle:{name}"

        def evict(handle, name=name):
            if name in fail_evict:
                raise RuntimeError(f"evict failed: {name}")
            resident_now.discard(name)

        loader.register(name, load, evict)
    return loader, resident_now, violations


def test_acquire_loads_and_records():
    loader, resident_now, violations = make_loader()
    assert loader.acquire("llm") == "handle:llm"
    assert loader.current is not None and loader.current.name == "llm"
    assert resident_now == {"llm"}
    assert violations == []


def test_switching_evicts_previous_first():
    loader, resident_now, violations = make_loader()
    loader.acquire("llm")
    loader.acquire("embeddings")
    loader.acquire("reranker")
    assert loader.events == [
        ("load", "llm"),
        ("evict", "llm"),
        ("load", "embeddings"),
        ("evict", "embeddings"),
        ("load", "reranker"),
    ]
    assert resident_now == {"reranker"}
    assert violations == []


def test_reacquire_current_is_noop():
    loader, _, _ = make_loader()
    first = loader.acquire("llm")
    assert loader.acquire("llm") is first
    assert loader.events == [("load", "llm")]


def test_five_full_cycles_never_co_resident():
    """Gate 0 shape: LLM -> embeddings -> reranker, 5 cycles, 15 loads."""
    loader, resident_now, violations = make_loader()
    for _ in range(5):
        for name in MODELS:
            loader.acquire(name)
    loader.evict()
    loads = [e for e in loader.events if e[0] == "load"]
    evicts = [e for e in loader.events if e[0] == "evict"]
    assert len(loads) == 15
    assert len(evicts) == 15
    assert resident_now == set()
    assert loader.current is None
    assert violations == []


def test_failed_load_leaves_no_resident():
    loader, resident_now, _ = make_loader(fail_load={"embeddings"})
    loader.acquire("llm")
    with pytest.raises(RuntimeError):
        loader.acquire("embeddings")
    assert loader.current is None
    assert resident_now == set()


def test_failed_evict_blocks_new_load():
    """If eviction cannot be proven, nothing else may load."""
    loader, resident_now, violations = make_loader(fail_evict={"llm"})
    loader.acquire("llm")
    with pytest.raises(RuntimeError):
        loader.acquire("embeddings")
    assert loader.current is not None and loader.current.name == "llm"
    assert resident_now == {"llm"}
    assert ("load", "embeddings") not in loader.events
    assert violations == []


def test_unknown_model_raises():
    loader, _, _ = make_loader()
    with pytest.raises(KeyError):
        loader.acquire("vision")


def test_duplicate_registration_raises():
    loader, _, _ = make_loader()
    with pytest.raises(ValueError):
        loader.register("llm", lambda: None, lambda h: None)


def test_evict_when_empty_is_noop():
    loader, _, _ = make_loader()
    loader.evict()
    assert loader.current is None
    assert loader.events == []


def test_resident_context_manager_evicts_on_exit():
    loader, resident_now, _ = make_loader()
    with loader.resident("llm") as handle:
        assert handle == "handle:llm"
        assert resident_now == {"llm"}
    assert resident_now == set()
    assert loader.current is None
