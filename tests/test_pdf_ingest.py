import json

import pytest

from voltmind.pdf_ingest import parse_worker_output, plan_batches


def test_plan_batches_even():
    assert plan_batches(10, 2) == [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]


def test_plan_batches_odd_tail():
    assert plan_batches(7, 2) == [(1, 2), (3, 4), (5, 6), (7, 7)]


def test_plan_batches_empty_and_invalid():
    assert plan_batches(0, 2) == []
    with pytest.raises(ValueError):
        plan_batches(10, 0)
    with pytest.raises(ValueError):
        plan_batches(-1, 2)


def test_parse_worker_output_ok():
    stdout = json.dumps(
        {"pages": [{"page": 3, "text": "a"}, {"page": 4, "text": "b"}],
         "rss_bytes": 123}
    )
    pages = parse_worker_output(stdout, 3, 4)
    assert [(p.page, p.text) for p in pages] == [(3, "a"), (4, "b")]


def test_parse_worker_output_wrong_pages_raises():
    stdout = json.dumps({"pages": [{"page": 3, "text": "a"}]})
    with pytest.raises(RuntimeError):
        parse_worker_output(stdout, 3, 4)


def test_parse_worker_output_non_json_raises():
    with pytest.raises(RuntimeError):
        parse_worker_output("not json", 1, 2)


def test_run_batch_large_output_no_deadlock(tmp_path, monkeypatch):
    # Regression: polling without reading stdout deadlocked once the
    # child's JSON filled the OS pipe buffer (real textbook batches).
    import json as _json

    import voltmind.pdf_ingest as pdf_ingest

    worker = tmp_path / "big_worker.py"
    worker.write_text(
        "import json, sys\n"
        "print(json.dumps({'pages': [{'page': 1, 'text': 'x' * 300000}],"
        " 'rss_bytes': 1}))\n")
    monkeypatch.setattr(pdf_ingest, "WORKER", worker)
    result = pdf_ingest.run_batch("ignored.pdf", 1, 1, timeout_s=30)
    assert len(result.pages[0].text) == 300000
