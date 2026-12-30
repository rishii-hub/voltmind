import json

from voltmind.rag import Chunk, Index
from voltmind.router import route
from voltmind.web import prompt_response


def test_routes():
    assert route("Design an RC low-pass filter with cutoff 1kHz").kind \
        == "design"
    assert route("What is Thevenin's theorem?").kind == "ask"
    assert route("How does a zener diode regulate voltage?").kind == "ask"
    assert route("555 timer 2kHz").kind == "design"
    assert route("hello").kind == "clarify"


class FakeEmbedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeReranker:
    def rerank(self, query, docs):
        return [1.0] * len(docs)


def test_prompt_response_ask_cited():
    chunk = Chunk("book.pdf", 4,
                  "The 555 frequency is f equals 1.44 divided by RC.",
                  [1.0, 0.0])
    index = Index([chunk])
    llm = lambda prompt: json.dumps({  # noqa: E731
        "answer": "f=1.44/RC",
        "citations": [{"source": 1,
                       "quote": "The 555 frequency is f equals 1.44"}]})
    data = prompt_response("What is the 555 frequency formula?", llm,
                           index=index, embedder=FakeEmbedder(),
                           reranker=FakeReranker())
    assert data["kind"] == "ask"
    assert data["confidence"] == "Cited"
    assert data["citations"][0]["page"] == 4


def test_prompt_response_clarify():
    data = prompt_response("hello", lambda prompt: "{}")
    assert data["kind"] == "clarify"


def test_answer_style_reaches_prompt():
    from voltmind.rag import Chunk, Hit, answer_prompt
    hits = [Hit(Chunk("b.pdf", 1, "text"), 1.0)]
    assert "numbered steps" in answer_prompt("q", hits, "steps")
    assert "only the final answer" in answer_prompt("q", hits, "answer")


def test_ask_fast_path_never_evicts_llm():
    from voltmind.study import ask_index
    chunk = Chunk("book.pdf", 4,
                  "zener diode regulates voltage zener voltage "
                  "regulation diode breakdown", [1.0, 0.0])
    evicted = []
    llm = lambda prompt: json.dumps({  # noqa: E731
        "answer": "It regulates.",
        "citations": [{"source": 1,
                       "quote": "zener diode regulates voltage"}]})
    result = ask_index("How does a zener diode regulate voltage?",
                       llm, index=Index([chunk]),
                       evict_llm=lambda: evicted.append(True))
    assert result.confidence == "Cited"
    assert evicted == []
