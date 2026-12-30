"""Study mode service: sequential embed -> rerank -> LLM over index."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .rag import Index, RagAnswer, answer

INDEX_PATH = Path("data/index.jsonl")

_cache: dict = {}


def load_index_cached(path: Path = INDEX_PATH) -> Index | None:
    if not path.exists():
        return None
    stamp = path.stat().st_mtime
    if _cache.get("stamp") != stamp:
        _cache["index"] = Index.load(path)
        _cache["stamp"] = stamp
    return _cache["index"]


def ask_index(question: str, llm: Callable[[str], str],
              index: Index | None = None,
              embedder=None, reranker=None,
              evict_llm: Callable[[], None] | None = None,
              style: str = "steps") -> RagAnswer:
    if index is None:
        index = load_index_cached()
        if index is None:
            return RagAnswer(
                "No books indexed yet. Run scripts/index_books.py first.",
                [], "Unverified", [])
    # Fast path: BM25 alone puts the right pages in the top 4 for
    # textbook questions (verified on the Kuphaldt corpus), and it
    # needs no embedding/reranker load, so the LLM stays warm.
    # Hybrid sequential path remains for weak lexical matches.
    if embedder is None and reranker is None:
        hits = index.search(question, None, top_k=4)
        raw = index.bm25(question)
        if hits and max(raw, default=0) >= 1.0:
            return answer(question, hits, llm, style=style)
    if evict_llm is not None:
        evict_llm()  # LLM out before CPU models load (Gate 0 rule)
    own_embedder = embedder is None
    if own_embedder:
        from .text_models import EmbeddingModel
        embedder = EmbeddingModel()
    try:
        query_vec = embedder.embed([question])[0]
    finally:
        if own_embedder:
            embedder.close()
    hits = index.search(question, query_vec, top_k=8)
    if hits:
        own_reranker = reranker is None
        if own_reranker:
            from .text_models import RerankerModel
            reranker = RerankerModel()
        try:
            scores = reranker.rerank(question,
                                     [h.chunk.text for h in hits])
        finally:
            if own_reranker:
                reranker.close()
        hits = [h for _, h in sorted(zip(scores, hits),
                                     key=lambda t: -t[0])][:4]
    return answer(question, hits, llm, style=style)
