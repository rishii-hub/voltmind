import json

from voltmind.rag import Index, answer, chunk_pages, verify_quote

PAGES = [
    (1, "Ohm's law states voltage equals current times resistance. " * 3),
    (4, "In astable mode the 555 frequency is f equals 1.44 divided by "
        "(RA plus twice RB) times C. Duty cycle depends on RA and RB."),
    (5, "Inverting amplifier gain equals negative Rf divided by Rin."),
]


def fake_embed(texts):
    vocab = ["555", "frequency", "astable", "ohm", "gain", "rf"]
    return [[float(t.lower().count(w)) for w in vocab] for t in texts]


def make_index():
    chunks = chunk_pages("book.pdf", PAGES)
    for chunk, vec in zip(chunks, fake_embed([c.text for c in chunks])):
        chunk.embedding = vec
    return Index(chunks)


def test_chunk_pages_keeps_page_numbers():
    chunks = chunk_pages("book.pdf", PAGES)
    assert {c.page for c in chunks} == {1, 4, 5}


def test_hybrid_search_finds_555_page():
    index = make_index()
    q = "555 astable frequency formula"
    hits = index.search(q, fake_embed([q])[0], top_k=3)
    assert hits and hits[0].chunk.page == 4


def test_verify_quote():
    chunk = "In astable mode the 555 frequency is f equals 1.44 divided by C."
    assert verify_quote("the 555 frequency is f equals 1.44", chunk)
    assert not verify_quote("the 555 frequency is f equals 9.99", chunk)
    assert not verify_quote("", chunk)


def test_answer_cited_only_with_verified_quote():
    index = make_index()
    q = "555 astable frequency"
    hits = index.search(q, fake_embed([q])[0], top_k=2)
    good = lambda prompt: json.dumps({  # noqa: E731
        "answer": "f = 1.44/((RA+2RB)C)",
        "citations": [{"source": 1,
                       "quote": "the 555 frequency is f equals 1.44"}]})
    result = answer(q, hits, good)
    assert result.confidence == "Cited"
    assert result.citations[0]["page"] == 4
    assert result.citations[0]["verified"]

    fabricated = lambda prompt: json.dumps({  # noqa: E731
        "answer": "f = 9.99/RC",
        "citations": [{"source": 1, "quote": "frequency is 9.99 over RC"}]})
    result = answer(q, hits, fabricated)
    assert result.confidence == "Unverified"


def test_answer_no_hits_is_honest():
    result = answer("anything", [], lambda prompt: "{}")
    assert result.answer == "Not in the indexed text."
    assert result.confidence == "Unverified"


def test_index_roundtrip(tmp_path):
    index = make_index()
    path = tmp_path / "index.jsonl"
    index.save(path)
    loaded = Index.load(path)
    assert len(loaded.chunks) == len(index.chunks)
    assert loaded.chunks[0].embedding == index.chunks[0].embedding


def test_verify_quote_hyphenated_line_break():
    chunk = ("Zener diodes regulate voltage by acting as complementary "
             "loads, drawing more or less cur- rent as necessary")
    assert verify_quote(
        "drawing more or less current as necessary", chunk)


def test_answer_reassigns_misattributed_quote():
    from voltmind.rag import Chunk, Hit
    hits = [Hit(Chunk("book.pdf", 4,
                      "In astable mode the 555 frequency is f equals "
                      "1.44 divided by (RA plus twice RB) times C."), 1.0),
            Hit(Chunk("book.pdf", 5, "Op-amp gain basics."), 0.5)]
    q = "555 astable frequency"
    # quote is real (p.4 chunk) but model cites source 2
    llm = lambda prompt: json.dumps({  # noqa: E731
        "answer": "f = 1.44/((RA+2RB)C)",
        "citations": [{"source": 2,
                       "quote": "the 555 frequency is f equals 1.44"}]})
    result = answer(q, hits, llm)
    assert result.confidence == "Cited"
    assert result.citations[0]["page"] == 4
