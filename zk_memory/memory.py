"""zk_memory.Memory — the public embeddable object.

A host-agnostic zettelkasten memory rooted at an explicit corpus
directory. ``llm`` (an injected ``StructuredLLM``) and ``tracer`` are
optional; without an LLM, the retain motions are no-ops but all corpus
operations (search / read / write / merge / tend) still work.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from zk_memory import corpus
from zk_memory import probe
from zk_memory.ingest import (
    accept as _ingest_accept,
    next_unit as _ingest_next,
    set_spine as _ingest_spine,
    skip as _ingest_skip,
    start as _ingest_start,
    status as _ingest_status,
)
from zk_memory.indexing import IndexProvider, get_provider
from zk_memory.integrate import integrate as _integrate
from zk_memory.judge import StructuredLLM
from zk_memory.retain import retain_messages, retain_turn
from zk_memory.split import split_note as _split_note
from zk_memory.tend import tend_writes as _tend_writes

logger = logging.getLogger(__name__)


class Memory:
    """Zettelkasten memory: corpus operations plus LLM-judged retain.

    Args:
        root: the corpus directory (created lazily on write).
        llm: an optional ``StructuredLLM`` callable for the retain
            pipeline. None disables retain (corpus ops still work).
        tracer: an optional ``callable(event, root, **fields)`` diagnostic
            tracer. Defaults to ``zk_memory.probe.trace``.
        backend: default search backend — "auto" | "rg" | "fts" (or any
            ``register_backend``-ed name). "rg" suits a shared/multi-host
            corpus (stateless, live reads).
        index: an ``IndexProvider`` object. Takes precedence over
            ``backend`` — the DI seam for a custom recall engine. Ignored
            when a per-call ``backend``/``index`` is passed to ``search``.
        source: default attribution (host/agent name) stamped into notes
            this Memory writes/merges unless overridden per call.
    """

    def __init__(
        self,
        root,
        llm: Optional[StructuredLLM] = None,
        tracer: Any = None,
        *,
        backend: str = "auto",
        index: Any = None,
        source: Optional[str] = None,
    ) -> None:
        self._root = Path(root)
        self._llm = llm
        self._tracer = tracer if tracer is not None else probe.trace
        self._backend = backend
        self._index: IndexProvider = get_provider(index if index is not None else backend)
        self._source = source

    @property
    def root(self) -> Path:
        return self._root

    @property
    def llm(self) -> Optional[StructuredLLM]:
        return self._llm

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def index(self) -> IndexProvider:
        return self._index

    @property
    def source(self) -> Optional[str]:
        return self._source

    # ------------------------------------------------------------------
    # Corpus operations — root-bound wrappers over zk_memory.corpus
    # ------------------------------------------------------------------

    def list_notes(self) -> list[dict[str, Any]]:
        return corpus.list_notes(self._root)

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        rebuild_index: bool = False,
        backend: Optional[str] = None,
        index: Any = None,
    ) -> list[dict[str, Any]]:
        if index is not None:
            provider = index
        elif backend is not None:
            provider = get_provider(backend)
        else:
            provider = self._index
        return corpus.search(
            query, self._root, limit=limit, rebuild_index=rebuild_index, index=provider
        )

    def read(self, ref: str, *, resolve_links: bool = True) -> dict[str, Any]:
        return corpus.read(ref, self._root, resolve_links=resolve_links)

    def write(
        self, slug: str, title: str, body: str, *, source: Optional[str] = None
    ) -> dict[str, Any]:
        if source is None:
            source = self._source
        return corpus.write(slug, title, body, self._root, source=source)

    def merge(
        self, ref: str, fragment: str, *, source: Optional[str] = None
    ) -> dict[str, Any]:
        if source is None:
            source = self._source
        return corpus.merge(ref, fragment, self._root, source=source)

    def tend(self, action: str, *args: str) -> dict[str, Any]:
        return corpus.tend(action, self._root, *args)

    # ------------------------------------------------------------------
    # Retain pipeline (LLM-judged; no-ops without an llm)
    # ------------------------------------------------------------------

    def retain_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        source: Optional[str] = None,
    ) -> list[str]:
        """Distill one turn and write/merge its candidates. Returns the
        list of retained labels (empty when nothing was retained or no
        LLM is configured)."""
        if source is None:
            source = self._source
        return retain_turn(
            self._root, self._llm, self._tracer,
            user_content, assistant_content, session_id=session_id, source=source,
            index=self._index,
        )

    def retain_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        source: Optional[str] = None,
    ) -> list[str]:
        """Distill a compaction batch and write/merge its candidates.
        Returns the list of retained labels."""
        if source is None:
            source = self._source
        return retain_messages(
            self._root, self._llm, self._tracer, messages, session_id=session_id,
            source=source, index=self._index,
        )

    def tend_writes(
        self,
        *,
        limit: int = 20,
        split_sweep: int = 0,
        source: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """The content gardener pass: reconcile the most recent writes
        against the corpus (delayed integration of the cheap write path).

        Recent writes are the highest-priority candidates. Each is merged
        (append-only fold into an existing note + retired to .archive/),
        linked (out-links to related notes), or kept. ``decision`` notes
        never merge. No-op (returns []) without an ``llm``. Returns a list
        of ``{ref, slug, action, target?, links?}`` per candidate.

        ``split_sweep`` (>0) authorizes the gardener to de-merge the top N
        notes surfaced by the mechanical ``split_candidates`` sweep (Z12) —
        the only way a split happens during gardening.
        """
        if source is None:
            source = self._source
        return _tend_writes(
            self._root, self._llm, self._tracer, limit=limit, source=source,
            split_sweep=split_sweep, index=self._index,
        )

    def integrate(
        self,
        content: str,
        *,
        topic: str,
        kind: str = "concept",
        title: Optional[str] = None,
        slug: Optional[str] = None,
        choice: Optional[str] = None,
        rationale: Optional[str] = None,
        source: Optional[str] = None,
        index: Any = None,
    ) -> dict[str, Any]:
        """The careful write: place one atomic memory so it integrates with
        the corpus — merge into the right existing note, else create a new one.

        This is the same judgment spine the capture-time (``retain_turn``)
        and gardener (``tend_writes``) paths compose over: search the topic,
        judge merge-vs-create against the fetched hits, verify the merge
        target, then append (append-only) or write. Requires an ``llm``;
        without one returns ``{"action": "error", "err": ...}``.

        Returns ``{action, target?, path?, uuid?}``:
          - ``{"action": "merged", "target": <uuid>}`` — appended into an
            existing note.
          - ``{"action": "created", "path", "uuid"}`` — a new atomic note.
        """
        if source is None:
            source = self._source
        if index is None:
            index = self._index
        if self._llm is None:
            return {"action": "error", "err": "no LLM configured; integrate requires an llm"}
        return _integrate(
            self._root,
            content=content,
            topic=topic,
            kind=kind,
            llm=self._llm,
            source=source,
            index=index,
            title=title,
            slug=slug,
            choice=choice,
            rationale=rationale,
            tracer=self._tracer,
        )

    def split_note(
        self,
        ref: str,
        *,
        source: Optional[str] = None,
        max_fragments: int = 4,
    ) -> dict[str, Any]:
        """The de-merge / re-atomicize: split one biography note into a
        summary parent + atomic children (Z12).

        This is the volitional, explicit entry point — the caller names the
        note to split. The judge decides the parent summary and the child
        fragments (capped at ``max_fragments``); the original biography is
        retired to ``.archive/`` (reversible, never deleted). Requires an
        ``llm``; returns ``{"action": "error", ...}`` without one.

        Returns:
          - ``{"action": "not_split", "ref"}`` — judge declined.
          - ``{"action": "split", "parent": <slug>, "children": [...]}``.
          - ``{"action": "error", "err"}`` on failure.
        """
        if source is None:
            source = self._source
        if self._llm is None:
            return {"action": "error", "err": "no LLM configured; split requires an llm"}
        return _split_note(
            self._root, ref=ref, llm=self._llm, source=source,
            tracer=self._tracer, max_fragments=max_fragments,
        )

    # ------------------------------------------------------------------
    # Ingest — agent-driven source study (library never authors prose)
    # ------------------------------------------------------------------

    def ingest_start(self, source_dir, **kw) -> dict[str, Any]:
        if "source" not in kw:
            kw["source"] = self._source
        return _ingest_start(self._root, source_dir, **kw)

    def ingest_next(self, *, limit: int = 5) -> dict[str, Any]:
        return _ingest_next(self._root, index=self._index, limit=limit)

    def ingest_accept(self, **kw) -> dict[str, Any]:
        if kw.get("source") is None:
            kw["source"] = self._source
        return _ingest_accept(self._root, **kw)

    def ingest_skip(self, **kw) -> dict[str, Any]:
        return _ingest_skip(self._root, **kw)

    def ingest_status(self) -> dict[str, Any]:
        return _ingest_status(self._root)

    def ingest_spine(self, doc_id: str, **kw) -> dict[str, Any]:
        return _ingest_spine(self._root, doc_id, **kw)