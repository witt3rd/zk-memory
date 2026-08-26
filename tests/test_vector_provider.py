"""VectorProvider — FAISS vector recall over an injected EmbeddingProvider.

These exercise the DI seam: a VectorProvider is injected (never a backend
string) with a stub EmbeddingProvider that maps text to fixed, deterministic
vectors. faiss is an optional extra; tests skip when it (or numpy) is absent,
mirroring the rg tests' skip-on-missing-tool pattern.
"""

from __future__ import annotations

import json
import sys

import pytest

from zk_memory.indexing import VectorProvider


def _faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _faiss_available(), reason="faiss/numpy not installed")


class _StubEmbedder:
    """Maps each text to a deterministic vector so retrieval is testable."""

    name = "stub"

    def __init__(self, dims: int = 4) -> None:
        self.dims = dims
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[float(len(t)) + i, 1.0, float(len(t) * 0.1), 0.0] for i, t in enumerate(texts)]


@pytest.fixture
def root(tmp_path):
    corpus = tmp_path / "zk"
    corpus.mkdir()
    for slug, body in [
        ("apple", "apple banana fruit"),
        ("zebra", "zebra stripes mammal"),
        ("ocean", "ocean waves water"),
    ]:
        (corpus / f"{slug}.md").write_text(f"# {slug}\n\n{body}\n")
    return corpus


def test_vector_provider_returns_ranked_hits(root):
    vp = VectorProvider(_StubEmbedder())
    hits = vp.search(root, "apple", limit=3)
    assert hits, "expected some hits"
    assert all("score" in h and "_rank" in h for h in hits)
    # ranked by distance ascending (lower = closer)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores)


def test_vector_provider_without_embedder_returns_empty(root):
    assert VectorProvider(None).search(root, "apple") == []


def test_vector_provider_embeds_query_and_corpus(root):
    embedder = _StubEmbedder()
    vp = VectorProvider(embedder)
    vp.search(root, "apple", limit=2)
    # corpus build first (3 bodies), then the query
    assert len(embedder.calls) == 2
    assert len(embedder.calls[0]) == 3
    assert len(embedder.calls[1]) == 1


def test_vector_provider_caches_index_across_queries(root):
    embedder = _StubEmbedder()
    vp = VectorProvider(embedder)
    vp.search(root, "q1", limit=2)
    calls_after_first = len(embedder.calls)
    vp.search(root, "q2", limit=2)
    # corpus re-embed skipped (signature unchanged); only the query embedded
    assert len(embedder.calls) == calls_after_first + 1


def test_vector_provider_rebuilds_when_corpus_changes(root):
    embedder = _StubEmbedder()
    vp = VectorProvider(embedder)
    vp.search(root, "q1", limit=2)
    (root / "new.md").write_text("# new\n\nbrand new note about everything\n")
    vp.search(root, "q2", limit=2)
    # corpus changed -> re-embed only the new note (plus the query)
    assert any(len(c) == 1 and "brand new" in c[0] for c in embedder.calls)


def test_vector_provider_missing_corpus_returns_empty():
    from pathlib import Path
    vp = VectorProvider(_StubEmbedder())
    assert vp.search(Path("/nonexistent/zk"), "q") == []


def test_vector_provider_embed_failure_returns_empty(root, monkeypatch):
    class _Boom:
        name = "boom"

        def embed(self, texts):
            raise RuntimeError("embed failed")

    assert VectorProvider(_Boom()).search(root, "q") == []


def test_vector_index_pins_model_and_dims(root):
    from zk_memory.indexing import EmbedderMismatch
    from zk_memory.sidecar import vector_meta_path

    class _Named(_StubEmbedder):
        def __init__(self, model, dims=4):
            super().__init__(dims=dims)
            self.model = model

    VectorProvider(_Named("qwen/qwen3-embedding-4b")).search(root, "apple", limit=1)
    meta = json.loads(vector_meta_path(root).read_text())
    assert meta["model"] == "qwen/qwen3-embedding-4b"
    assert meta["dims"] == 4

    with pytest.raises(EmbedderMismatch, match="qwen/qwen3-embedding-4b"):
        VectorProvider(_Named("other-model")).search(root, "apple", limit=1)

    hits = VectorProvider(_Named("other-model")).search(root, "apple", limit=1, rebuild_index=True)
    assert hits
    meta = json.loads(vector_meta_path(root).read_text())
    assert meta["model"] == "other-model"


def test_vector_index_persists_across_instances(root):
    embedder = _StubEmbedder()
    VectorProvider(embedder).search(root, "apple", limit=1)
    corpus_calls = [c for c in embedder.calls if len(c) > 1]
    assert len(corpus_calls) == 1

    other = _StubEmbedder()
    VectorProvider(other).search(root, "apple", limit=1)
    assert all(len(c) == 1 for c in other.calls)


def test_vector_index_dims_mismatch_raises(root):
    from zk_memory.indexing import EmbedderMismatch

    class _Wide(_StubEmbedder):
        model = "same-model"

        def embed(self, texts):
            self.calls.append(texts)
            return [[1.0, 2.0, 3.0, 4.0, 5.0] for _ in texts]

    class _Narrow(_StubEmbedder):
        model = "same-model"

    VectorProvider(_Narrow()).search(root, "q", limit=1)
    with pytest.raises(EmbedderMismatch, match="dims"):
        VectorProvider(_Wide()).search(root, "q", limit=1)