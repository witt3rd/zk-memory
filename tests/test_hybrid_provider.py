"""HybridProvider — vector + lexical fusion (no faiss needed; both halves
are stubbed, so these run in the plain test venv)."""

from __future__ import annotations

import pytest

from zk_memory.indexing import HybridProvider


class _Stub:
    def __init__(self, name, hits=None, error=False):
        self.name = name
        self._hits = hits or []
        self._error = error
        self.calls = []

    def search(self, root, query, *, limit=8, rebuild_index=False):
        self.calls.append({"query": query, "limit": limit})
        if self._error:
            raise RuntimeError("engine down")
        return [dict(h) for h in self._hits][:limit]


@pytest.fixture
def root(tmp_path):
    corpus = tmp_path / "zk"
    corpus.mkdir()
    return corpus


def _hit(uuid, title="T"):
    return {"uuid": uuid, "slug": f"s-{uuid}", "path": f"p-{uuid}.md", "title": title, "score": 1.0}


def test_interleaves_vector_first(root):
    v = _Stub("vector", [_hit("v1"), _hit("v2"), _hit("v3")])
    l = _Stub("lexical", [_hit("l1"), _hit("l2")])
    out = HybridProvider(v, l).search(root, "q", limit=5)
    assert [h["uuid"] for h in out] == ["v1", "l1", "v2", "l2", "v3"]
    assert all(h["_via"] == ("vector" if h["uuid"].startswith("v") else "lexical") for h in out)


def test_dedupes_by_identity_keeping_first_via(root):
    """The same note surfaced by both engines appears once — as the vector
    hit (vector-first interleave wins the slot)."""
    shared = _hit("both")
    v = _Stub("vector", [shared.copy()])
    l = _Stub("lexical", [shared.copy(), _hit("only-l")])
    out = HybridProvider(v, l).search(root, "q", limit=5)
    assert [h["uuid"] for h in out] == ["both", "only-l"]
    assert out[0]["_via"] == "vector"


def test_each_half_degrades_independently(root):
    v = _Stub("vector", [])  # e.g. faiss/embedder missing -> []
    l = _Stub("lexical", [_hit("l1")])
    assert [h["uuid"] for h in HybridProvider(v, l).search(root, "q")] == ["l1"]

    v2 = _Stub("vector", [_hit("v1")])
    l2 = _Stub("lexical", [], error=True)  # engine raised -> treated as []
    out = HybridProvider(v2, l2).search(root, "q")
    assert [h["uuid"] for h in out] == ["v1"]


def test_no_vector_is_pure_lexical(root):
    l = _Stub("lexical", [_hit("l1"), _hit("l2")])
    out = HybridProvider(None, l).search(root, "q", limit=1)
    assert [h["uuid"] for h in out] == ["l1"]


def test_both_empty_returns_empty(root):
    assert HybridProvider(_Stub("vector"), _Stub("lex")).search(root, "q") == []


def test_embedder_mismatch_is_not_swallowed(root):
    from zk_memory.indexing import EmbedderMismatch

    class _Boom(_Stub):
        def search(self, *a, **k):
            raise EmbedderMismatch("pinned to other-model")

    with pytest.raises(EmbedderMismatch, match="other-model"):
        HybridProvider(_Boom("vector"), _Stub("lex", [_hit("l1")])).search(root, "q")


def test_limit_truncates_after_fusion(root):
    v = _Stub("vector", [_hit(f"v{i}") for i in range(4)])
    l = _Stub("lexical", [_hit(f"l{i}") for i in range(4)])
    out = HybridProvider(v, l).search(root, "q", limit=3)
    assert len(out) == 3
    assert [h["uuid"] for h in out] == ["v0", "l0", "v1"]


def test_passes_query_and_limit_to_halves(root):
    v = _Stub("vector")
    l = _Stub("lexical")
    HybridProvider(v, l).search(root, "find me", limit=7)
    assert v.calls == [{"query": "find me", "limit": 7}]
    assert l.calls == [{"query": "find me", "limit": 7}]


def test_empty_query_short_circuits(root):
    v = _Stub("vector", [_hit("v1")])
    assert HybridProvider(v, None).search(root, "") == []
    assert v.calls == []