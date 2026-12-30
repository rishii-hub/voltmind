#!/usr/bin/env python3
"""Ask the indexed books a question; answer is Cited or honest.

    uv run --python 3.12 --extra rag python scripts/ask.py "question"

Sequential residents: embed query -> evict -> rerank -> evict -> LLM.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.ollama_client import OllamaClient  # noqa: E402
from voltmind.rag import Index, answer  # noqa: E402
from voltmind.text_models import EmbeddingModel, RerankerModel  # noqa: E402

MODEL = "qwen2.5:3b-instruct-q4_K_M"


def main() -> int:
    if len(sys.argv) < 2:
        print('usage: ask.py "your question"')
        return 2
    question = " ".join(sys.argv[1:])
    index = Index.load("data/index.jsonl")
    print(f"{len(index.chunks)} chunks indexed")

    client = OllamaClient()
    if client.running_models():
        client.evict(MODEL)
    embedder = EmbeddingModel()
    query_vec = embedder.embed([question])[0]
    embedder.close()

    hits = index.search(question, query_vec, top_k=8)
    reranker = RerankerModel()
    scores = reranker.rerank(question, [h.chunk.text for h in hits])
    reranker.close()
    hits = [h for _, h in sorted(zip(scores, hits),
                                 key=lambda t: -t[0])][:4]
    print("sources:", [(h.chunk.doc, h.chunk.page) for h in hits])

    def llm(prompt: str) -> str:
        return client.generate(MODEL, prompt, seed=42, temperature=0.0,
                               num_ctx=4096, num_predict=384
                               ).get("response", "")

    result = answer(question, hits, llm)
    client.evict(MODEL)
    print(f"\nQ: {question}\nA: {result.answer}")
    for cite in result.citations:
        print(f"  [{cite['doc']} p.{cite['page']}] "
              f"verified={cite['verified']} quote={cite['quote'][:140]!r}")
    print(f"confidence: {result.confidence}")
    return 0 if result.confidence == "Cited" else 1


if __name__ == "__main__":
    raise SystemExit(main())
