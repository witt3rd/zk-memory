"""The corpus state sidecar — every non-note artifact the library plants.

When someone points at a directory and says "this is where my zk corpus
lives", the library must keep ALL of its state under that one directory —
never scatter derived/diagnostic files beside it (a parent-directory leak
that breaks the "adopt = point me at the dir" contract on shared volumes).

Footprint:

    <root>/
      *.md               # the notes themselves
      .zk/               # the planted sidecar (library state)
        lock             # merge flock
        index/           # LanceDB FTS (derived, rebuildable)
          vector/        # FAISS + embedder pin (model, dims — must not mix)
        trace.jsonl       # diagnostic trace
        ingest/          # agent-study job (per-doc cursors; never authors prose)
          converted/     # markitdown cache (derived .md; rebuildable)
      .archive/           # retired notes (reversible, never deleted)

This module is the single source of truth for sidecar paths, so no other
module hardcodes a `root.parent` or a dotfile name.
"""

from __future__ import annotations

from pathlib import Path

SIDECAR_DIRNAME = ".zk"
LOCK_FILENAME = "lock"
INDEX_DIRNAME = "index"
TRACE_FILENAME = "trace.jsonl"
INGEST_DIRNAME = "ingest"


def sidecar_dir(root: Path) -> Path:
    """The state sidecar directory inside the corpus root."""
    return Path(root) / SIDECAR_DIRNAME


def lock_path(root: Path) -> Path:
    return sidecar_dir(root) / LOCK_FILENAME


def index_dir(root: Path) -> Path:
    return sidecar_dir(root) / INDEX_DIRNAME


def trace_path(root: Path) -> Path:
    return sidecar_dir(root) / TRACE_FILENAME


def ingest_dir(root: Path) -> Path:
    return sidecar_dir(root) / INGEST_DIRNAME


def ingest_job_path(root: Path) -> Path:
    return ingest_dir(root) / "job.json"


def ingest_docs_dir(root: Path) -> Path:
    return ingest_dir(root) / "docs"


def ingest_progress_path(root: Path) -> Path:
    return ingest_dir(root) / "progress.jsonl"


def ingest_lock_path(root: Path) -> Path:
    return ingest_dir(root) / "lock"


def ingest_converted_dir(root: Path) -> Path:
    return ingest_dir(root) / "converted"


def vector_dir(root: Path) -> Path:
    return index_dir(root) / "vector"


def vector_meta_path(root: Path) -> Path:
    return vector_dir(root) / "meta.json"


def vector_index_path(root: Path) -> Path:
    return vector_dir(root) / "index.faiss"


def vector_rows_path(root: Path) -> Path:
    return vector_dir(root) / "rows.json"