"""CPU ONNX embedding + cross-encoder reranker wrappers (Gate 0 step 3).

Both run on CPU via FastEmbed/ONNX Runtime so the 4 GB GPU belongs to
the LLM alone. Imports are lazy: the core package must stay importable
(and testable) without the optional `rag` extra installed.

Eviction honesty note: deleting an ONNX session and gc.collect() is
the best available release; the Python allocator may keep RSS pages
for reuse. Gate 0 therefore asserts residency transitions and /api/ps
state, and *reports* RSS rather than asserting it drops to baseline.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from typing import Any

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # 384-dim
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def _require_fastembed() -> Any:
    try:
        import fastembed
    except ModuleNotFoundError as exc:
        if exc.name == "fastembed":
            raise RuntimeError(
                "fastembed is not installed; run: "
                "uv sync --python 3.12 --extra rag"
            ) from exc
        raise
    except ImportError as exc:
        # Installed but broken — e.g. onnxruntime DLL load failure on
        # Windows when the VC++ 2015-2022 redistributable is missing
        # or too old. Surface the real cause, not "not installed".
        raise RuntimeError(
            f"fastembed is installed but failed to import: {exc}. "
            "On Windows this is usually a missing/outdated Microsoft "
            "Visual C++ 2015-2022 Redistributable (x64): "
            "winget install --id Microsoft.VCRedist.2015+.x64 -e"
        ) from exc
    return fastembed


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        if factory is not None:
            self._model = factory(model_name)
        else:
            fastembed = _require_fastembed()
            self._model = fastembed.TextEmbedding(model_name=model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            raise RuntimeError("embedding model already evicted")
        vectors = [list(map(float, v)) for v in self._model.embed(list(texts))]
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"expected {len(texts)} embeddings, got {len(vectors)}"
            )
        dims = {len(v) for v in vectors}
        if len(dims) > 1:
            raise RuntimeError(f"inconsistent embedding dims: {dims}")
        return vectors

    def close(self) -> None:
        self._model = None
        gc.collect()


class RerankerModel:
    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        if factory is not None:
            self._model = factory(model_name)
        else:
            _require_fastembed()
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if self._model is None:
            raise RuntimeError("reranker model already evicted")
        scores = [float(s) for s in self._model.rerank(query, list(documents))]
        if len(scores) != len(documents):
            raise RuntimeError(
                f"expected {len(documents)} rerank scores, got {len(scores)}"
            )
        return scores

    def close(self) -> None:
        self._model = None
        gc.collect()
