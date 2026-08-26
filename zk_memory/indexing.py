"""zk_memory.indexing — the index-provider abstraction for recall.

Recall is a pluggable engine behind a single contract (``IndexProvider``).
``zk_memory.corpus.search`` resolves a provider from a ``backend`` string
("auto" | "rg" | "fts"), a config env var (``ZK_MEMORY_BACKEND``), or an
injected provider object, then delegates the query.

Built-ins:

  - ``RgProvider``      — ripgrep over live files. Stateless, single-writer
    safe on shared/multi-host corpora (a mutable index is a concurrency
    hazard there; recall just reads files).
  - ``LanceDBProvider`` — LanceDB FTS (the ``zk-memory[lancedb]`` extra).
    Returns [] when lancedb is absent — explicit fts-only recall never
    silently degrades to rg.
  - ``AutoProvider``    — composite: try LanceDB, fall back to rg on
    ImportError. The default.
  - ``VectorProvider``  — FAISS vector similarity over an injected
    ``EmbeddingProvider`` (the ``zk-memory[faiss]`` extra). Needs an
    embedder, so it is injected (never a backend string). The index is
    pinned on disk under ``.zk/index/vector/`` (model + dims); a different
    embedder is refused unless ``rebuild_index=True``.
  - ``HybridProvider``  — vector + lexical fusion: interleaves both halves'
    hits vector-first, dedup by note identity. Injected, like vector.

Third parties can plug in their own engine two ways: pass an
``IndexProvider`` instance straight to ``Memory(index=...)`` /
``corpus.search(..., index=...)`` (true DI — e.g. a remote/vector/BM25
service), or ``register_backend(name, provider)`` so it is selectable by a
``backend="name"`` string / env var like the built-ins.

Recall never hard-fails *except* ``EmbedderMismatch``: mixing embedders or
dimensions on a pinned FAISS index is refused (a silent mix would be a
corrupt index). A missing tool or unavailable backend still degrades to []
or to rg.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class IndexProvider(Protocol):
    """A full-text recall engine over a flat corpus directory.

    ``search`` returns ranked note dicts ({uuid, title, slug, path, date,
    kind, score, ...}); it must not raise for a missing corpus or a missing
    tool (return [] instead).
    """

    name: str

    def search(
        self,
        root: Path,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Maps text to dense vectors — the injectable embedder for vector recall.

    The counterpart to ``StructuredLLM``: the library never imports a
    provider SDK. A caller supplies an object (e.g. an OpenAI-compatible
    ``/v1/embeddings`` adapter, a local model) whose ``embed`` returns one
    vector per input text. ``embed`` must not raise on a transient failure;
    return a best-effort list (callers treat a short/failed result as a
    recall miss).

    ``name`` is the adapter. ``model`` (optional) is the pin identity
    written to ``.zk/index/vector/meta.json`` — e.g.
    ``qwen/qwen3-embedding-4b``. Dimensions are taken from the vectors.
    """

    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class EmbedderMismatch(ValueError):
    """On-disk FAISS index was built with a different model or dimensions."""


def _embedder_model(embedder: Any) -> str:
    return str(getattr(embedder, "model", None) or getattr(embedder, "name", None) or "unknown")


# ---------------------------------------------------------------------------
# Built-ins
# ---------------------------------------------------------------------------


class RgProvider:
    """Ripgrep over live files — stateless, shared-corpus safe."""

    name = "rg"

    def search(
        self,
        root: Path,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
    ) -> list[dict[str, Any]]:
        rg = shutil.which("rg")
        if not rg:
            return []
        try:
            proc = subprocess.run(
                [rg, "-l", "-i", "--", query, str(root)],
                capture_output=True, text=True, timeout=15,
            )
        except (subprocess.TimeoutExpired, OSError):
            return []
        files = [Path(line) for line in proc.stdout.splitlines() if line]
        from zk_memory.corpus import read_note_meta
        hits: list[dict[str, Any]] = []
        for f in files[:limit]:
            note = read_note_meta(f)
            if note:
                body = (f.read_text(errors="replace") or "").lower()
                note["score"] = body.count(query.lower())
                hits.append(note)
        hits.sort(key=lambda n: n.get("score", 0), reverse=True)
        return hits


def _fts_or_none(
    root: Path,
    query: str,
    *,
    limit: int,
    rebuild: bool,
) -> list[dict[str, Any]] | None:
    """Run LanceDB FTS; return None (not []) when lancedb is unavailable so
    callers can tell "no results" from "no engine"."""
    try:
        from zk_memory.fts import run_fts
        return run_fts(root, query, limit=limit, rebuild=rebuild)
    except ImportError:
        return None


class LanceDBProvider:
    """LanceDB FTS (the ``zk-memory[lancedb]`` extra).

    Explicit fts-only recall: returns [] when lancedb is absent — it never
    silently degrades to ripgrep (callers that want the fallback use
    ``AutoProvider``).
    """

    name = "fts"

    def search(
        self,
        root: Path,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
    ) -> list[dict[str, Any]]:
        res = _fts_or_none(root, query, limit=limit, rebuild=rebuild_index)
        return res if res is not None else []


class AutoProvider:
    """Composite: try LanceDB FTS, fall back to ripgrep on ImportError."""

    name = "auto"

    def __init__(self, rg: IndexProvider | None = None) -> None:
        self.rg: IndexProvider = rg if rg is not None else RgProvider()

    def search(
        self,
        root: Path,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
    ) -> list[dict[str, Any]]:
        res = _fts_or_none(root, query, limit=limit, rebuild=rebuild_index)
        if res is not None:
            return res
        return self.rg.search(root, query, limit=limit, rebuild_index=rebuild_index)


class VectorProvider:
    """Vector-similarity recall over a corpus, backed by an injected
    ``EmbeddingProvider`` and a FAISS index.

    Not selectable by a ``backend="vector"`` string — it needs an embedder,
    so it is injected via ``Memory(index=VectorProvider(embedder))`` /
    ``corpus.search(..., index=...)`` (the DI seam). faiss is an optional
    extra (``zk-memory[faiss]``); a missing faiss or embedder degrades to []
    (never hard-fails).

    The index is pinned under ``<root>/.zk/index/vector/``: ``meta.json``
    records ``model`` + ``dims`` (and the corpus signature), ``index.faiss``
    holds the vectors. A later search with a different model or dimension
    raises ``EmbedderMismatch`` unless ``rebuild_index=True`` (replace the
    pin). Unchanged notes are not re-embedded.

    ``score`` is L2 distance (lower is better); ``_rank`` is search position.
    """

    name = "vector"

    def __init__(self, embedder: Any, *, metric: str = "l2") -> None:
        self.embedder: Any = embedder
        self.metric = metric
        self._sig: Any = None
        self._rows: list[dict[str, Any]] = []
        self._index: Any = None
        self._dims: int | None = None

    def search(
        self,
        root: Path,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
    ) -> list[dict[str, Any]]:
        if self.embedder is None:
            return []
        try:
            import faiss  # noqa: F401
            import numpy as np
        except ImportError:
            return []
        if not root.is_dir():
            return []
        self._ensure_index(root, np, rebuild=rebuild_index)
        if self._index is None:
            return []
        qv = self._embed([query])
        if not qv:
            return []
        if self._dims is not None and len(qv[0]) != self._dims:
            raise EmbedderMismatch(
                f"query embedding dims={len(qv[0])} != index dims={self._dims} "
                f"(model={_embedder_model(self.embedder)!r})"
            )
        query_vec = np.asarray(qv[0], dtype="float32").reshape(1, -1)
        distances, indices = self._index.search(query_vec, limit)
        out: list[dict[str, Any]] = []
        for rank, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(self._rows):
                continue
            note = dict(self._rows[idx])
            note["score"] = float(distances[0, rank])
            note["_rank"] = rank
            out.append(note)
        return out

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.embedder.embed(texts)
        except Exception:
            return []

    def _corpus_signature(self, root: Path) -> tuple:
        sig = []
        for f in sorted(root.glob("*.md")):
            st = f.stat()
            sig.append((f.name, int(st.st_mtime_ns), int(st.st_size)))
        return tuple(sig)

    def _ensure_index(self, root: Path, np: Any, *, rebuild: bool) -> None:
        from zk_memory.sidecar import vector_dir, vector_index_path, vector_meta_path, vector_rows_path

        sig = self._corpus_signature(root)
        model = _embedder_model(self.embedder)
        meta = _read_vector_meta(root)
        if meta and not rebuild:
            if meta.get("model") != model:
                raise EmbedderMismatch(
                    f"vector index pinned to model={meta.get('model')!r} dims={meta.get('dims')}; "
                    f"embedder is {model!r}. Pass rebuild_index=True to replace."
                )
        if not rebuild and sig == self._sig and self._index is not None:
            return
        if not rebuild and meta and meta.get("model") == model:
            loaded = _load_vector_store(root, np, sig)
            if loaded is not None:
                rows, index, dims = loaded
                if meta.get("dims") not in (None, dims):
                    raise EmbedderMismatch(
                        f"vector index pinned to dims={meta.get('dims')}; on-disk index is {dims}."
                    )
                self._rows, self._index, self._sig, self._dims = rows, index, sig, dims
                return

        from zk_memory.corpus import list_notes
        notes = list_notes(root)
        if not notes:
            self._rows, self._index, self._sig, self._dims = [], None, sig, None
            return

        vecs: list[list[float] | None] = [None] * len(notes)
        reuse = None if rebuild else _reuse_vectors(root, notes, np)
        to_embed: list[int] = []
        for i, note in enumerate(notes):
            if reuse is not None and note["path"] in reuse:
                vecs[i] = reuse[note["path"]]
            else:
                to_embed.append(i)
        if to_embed:
            fresh = self._embed([notes[i]["body"] for i in to_embed])
            if len(fresh) != len(to_embed):
                self._rows, self._index, self._sig = [], None, sig
                return
            for i, vec in zip(to_embed, fresh):
                vecs[i] = vec
        if any(v is None for v in vecs):
            self._rows, self._index, self._sig = [], None, sig
            return
        emb = np.asarray(vecs, dtype="float32")
        dims = int(emb.shape[1])
        if meta and not rebuild and meta.get("dims") not in (None, dims):
            raise EmbedderMismatch(
                f"vector index pinned to model={meta.get('model')!r} dims={meta.get('dims')}; "
                f"embedder produced dims={dims}."
            )
        import faiss
        index = faiss.IndexFlatL2(dims)
        index.add(emb)
        self._rows, self._index, self._sig, self._dims = notes, index, sig, dims
        _write_vector_store(root, notes, index, model=model, dims=dims, metric=self.metric, sig=sig)


def _read_vector_meta(root: Path) -> dict[str, Any] | None:
    from zk_memory.sidecar import vector_meta_path
    path = vector_meta_path(root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_vector_store(root: Path, np: Any, sig: tuple) -> tuple[list[dict[str, Any]], Any, int] | None:
    from zk_memory.sidecar import vector_index_path, vector_rows_path
    meta = _read_vector_meta(root)
    idx_path = vector_index_path(root)
    rows_path = vector_rows_path(root)
    if not meta or not idx_path.is_file() or not rows_path.is_file():
        return None
    files = meta.get("files") or []
    if tuple(tuple(x) for x in files) != sig:
        return None
    try:
        import faiss
        index = faiss.read_index(str(idx_path))
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(rows, list) or len(rows) != index.ntotal:
        return None
    from zk_memory.corpus import list_notes
    full = {n["path"]: n for n in list_notes(root)}
    rows = [dict(full.get(r.get("path"), r)) for r in rows]
    return rows, index, int(meta.get("dims") or index.d)


def _reuse_vectors(root: Path, notes: list[dict[str, Any]], np: Any) -> dict[str, list[float]] | None:
    from zk_memory.sidecar import vector_index_path, vector_rows_path
    idx_path = vector_index_path(root)
    rows_path = vector_rows_path(root)
    if not idx_path.is_file() or not rows_path.is_file():
        return None
    try:
        import faiss
        index = faiss.read_index(str(idx_path))
        old_rows = json.loads(rows_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    by_name: dict[str, tuple[int, float, int]] = {}
    for i, row in enumerate(old_rows):
        name = row.get("path") or row.get("slug")
        if name:
            by_name[str(name)] = (i, int(row.get("mtime") or 0), int(row.get("size") or 0))
    out: dict[str, list[float]] = {}
    for note in notes:
        key = note.get("path") or ""
        prev = by_name.get(key)
        if not prev:
            continue
        i, mtime, size = prev
        path = root / key
        if not path.is_file():
            continue
        st = path.stat()
        if int(st.st_mtime_ns) != mtime or int(st.st_size) != size:
            continue
        try:
            vec = index.reconstruct(i)
        except Exception:
            continue
        out[key] = np.asarray(vec, dtype="float32").tolist()
    return out or None


def _write_vector_store(
    root: Path,
    notes: list[dict[str, Any]],
    index: Any,
    *,
    model: str,
    dims: int,
    metric: str,
    sig: tuple,
) -> None:
    from zk_memory.sidecar import vector_dir, vector_index_path, vector_meta_path, vector_rows_path
    import faiss
    dest = vector_dir(root)
    dest.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(vector_index_path(root)))
    rows = []
    for name, mtime, size in sig:
        note = next((n for n in notes if n.get("path") == name), None) or {}
        path = root / name
        st = path.stat() if path.is_file() else None
        rows.append({
            "path": name,
            "uuid": note.get("uuid"),
            "title": note.get("title"),
            "slug": note.get("slug"),
            "mtime": (int(st.st_mtime_ns) if st else mtime),
            "size": (int(st.st_size) if st else size),
        })
    vector_rows_path(root).write_text(json.dumps(rows), encoding="utf-8")
    meta = {"model": model, "dims": dims, "metric": metric, "files": [list(x) for x in sig]}
    vector_meta_path(root).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


class HybridProvider:
    """Vector semantic recall fused with lexical recall — one ``IndexProvider``.

    Runs a vector half (semantic; needs an injected embedder) and a lexical
    half (keyword; FTS with rg fallback), then **interleaves** their hits
    vector-first (round-robin), deduplicating by note identity and
    truncating to ``limit``. Scores are NOT comparable across engines (L2
    distance vs BM25 vs term count), so each hit keeps its own engine's
    ``score`` and gains a ``_via`` marker ("vector" / "lexical") instead of
    a fused number.

    Like ``VectorProvider``, this needs an embedder, so it is NOT selectable
    by a backend string — inject it via ``Memory(index=HybridProvider(...))``
    / ``corpus.search(..., index=...)``. Each half degrades independently:
    a missing faiss/embedder leaves pure lexical recall and vice versa;
    both empty -> [].
    """

    name = "hybrid"

    def __init__(self, vector: IndexProvider | None, lexical: IndexProvider | None = None) -> None:
        self.vector = vector
        self.lexical = lexical if lexical is not None else AutoProvider()

    def search(
        self,
        root: Path,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
    ) -> list[dict[str, Any]]:
        if not root.is_dir() or limit <= 0:
            return []

        def _run(provider: IndexProvider | None, via: str) -> list[dict[str, Any]]:
            if provider is None or not query:
                return []
            try:
                hits = provider.search(root, query, limit=limit, rebuild_index=rebuild_index)
            except EmbedderMismatch:
                raise
            except Exception:
                return []
            out = []
            for h in hits or []:
                if not isinstance(h, dict):
                    continue
                h = dict(h)
                h["_via"] = via
                out.append(h)
            return out

        vec_hits = _run(self.vector, "vector")
        lex_hits = _run(self.lexical, "lexical")

        seen: set[tuple] = set()

        def key(h: dict[str, Any]) -> tuple:
            for k in ("uuid", "slug", "path"):
                v = h.get(k)
                if v:
                    return (k, str(v))
            return ("body", hash(h.get("body", "")))

        fused: list[dict[str, Any]] = []
        i = j = 0
        while len(fused) < limit and (i < len(vec_hits) or j < len(lex_hits)):
            if i < len(vec_hits):
                h = vec_hits[i]
                i += 1
                k = key(h)
                if k not in seen:
                    seen.add(k)
                    fused.append(h)
                    if len(fused) >= limit:
                        break
            if j < len(lex_hits) and len(fused) < limit:
                h = lex_hits[j]
                j += 1
                k = key(h)
                if k not in seen:
                    seen.add(k)
                    fused.append(h)
        return fused


# ---------------------------------------------------------------------------
# Registry + resolution
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, Any] = {
    "auto": AutoProvider,
    "rg": RgProvider,
    "fts": LanceDBProvider,
}


def register_backend(name: str, provider: Any) -> None:
    """Register a named provider (an ``IndexProvider`` instance or a
    zero-arg factory) so it is selectable via ``backend="name"`` or the
    ``ZK_MEMORY_BACKEND`` env var, like the built-ins."""
    _REGISTRY[name] = provider


def get_provider(backend_or_index: Any = None) -> IndexProvider:
    """Resolve a backend name / config env / injected provider to an
    ``IndexProvider``.

    - an object with ``.search`` -> returned as-is (injected provider)
    - a registered name -> its factory is built
    - None -> ``ZK_MEMORY_BACKEND`` env, else "auto"
    - an unrecognized name -> "auto" (never hard-fails)
    """
    if hasattr(backend_or_index, "search"):
        return backend_or_index
    if backend_or_index is None:
        backend_or_index = os.environ.get("ZK_MEMORY_BACKEND", "auto")
    name = backend_or_index if isinstance(backend_or_index, str) else str(backend_or_index)
    factory = _REGISTRY.get(name) or _REGISTRY["auto"]
    if hasattr(factory, "search") and not isinstance(factory, type):
        return factory
    return factory()
