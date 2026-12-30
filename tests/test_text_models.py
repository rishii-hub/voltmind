import pytest

from voltmind.text_models import EmbeddingModel, RerankerModel


class FakeEmbedder:
    def embed(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeReranker:
    def rerank(self, query, documents):
        return [float(len(d)) for d in documents]


def test_embedding_roundtrip():
    model = EmbeddingModel(factory=lambda name: FakeEmbedder())
    vectors = model.embed(["a", "bb"])
    assert len(vectors) == 2
    assert all(len(v) == 3 for v in vectors)


def test_embedding_count_mismatch_raises():
    class Bad:
        def embed(self, texts):
            return [[0.1]]

    model = EmbeddingModel(factory=lambda name: Bad())
    with pytest.raises(RuntimeError):
        model.embed(["a", "b"])


def test_embedding_use_after_close_raises():
    model = EmbeddingModel(factory=lambda name: FakeEmbedder())
    model.close()
    with pytest.raises(RuntimeError):
        model.embed(["a"])


def test_rerank_scores():
    model = RerankerModel(factory=lambda name: FakeReranker())
    assert model.rerank("q", ["a", "abcd"]) == [1.0, 4.0]


def test_rerank_use_after_close_raises():
    model = RerankerModel(factory=lambda name: FakeReranker())
    model.close()
    with pytest.raises(RuntimeError):
        model.rerank("q", ["a"])
