"""Agent-driven source study — the library never authors the thought.

Ingesting a large markdown corpus is studying, not import. There is no
purely mechanical conversion (even with a supplied LLM). The notes belong
to the agent (or being) who writes them.

The mechanism: inventory sources, heading-aware reading windows, per-document
cursor, live-web hits, cite, write-or-merge, restart, status.
The agent: voice and judgment — the substance, and whether it belongs on
an existing node.

    start(root, source_dir)   # inventory + per-doc state
    next_unit(root)           # surface one window; stop
    accept(...)               # agent's prose → write | merge
    skip(...)                 # nothing here
    status(root)              # check-in
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from zk_memory import corpus
from zk_memory.sidecar import (
    ingest_converted_dir,
    ingest_dir,
    ingest_docs_dir,
    ingest_job_path,
    ingest_lock_path,
    ingest_progress_path,
)

KINDS = ("concept", "entity_update", "decision")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
DEFAULT_MAX_CHARS = 12_000
DEFAULT_GLOB = "**/*"
NATIVE_SUFFIXES = {".md", ".markdown"}
CONVERTIBLE_SUFFIXES = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls",
    ".html", ".htm", ".epub", ".csv", ".json", ".xml", ".txt",
    ".rst", ".ipynb", ".msg", ".rtf",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_native(path: Path) -> bool:
    return path.suffix.lower() in NATIVE_SUFFIXES


def _is_source(path: Path) -> bool:
    suf = path.suffix.lower()
    return suf in NATIVE_SUFFIXES or suf in CONVERTIBLE_SUFFIXES


def convert_to_markdown(path: Path) -> str:
    """Source file → markdown. Native .md is read through; anything else
    goes through markitdown (optional extra). Never authors a zettel."""
    if _is_native(path):
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        from markitdown import MarkItDown
    except ImportError as e:
        raise RuntimeError(
            "markitdown not installed — pip install 'zk-memory[markitdown]'"
        ) from e
    result = MarkItDown().convert_local(str(path))
    text = getattr(result, "text_content", None) or ""
    if not str(text).strip():
        raise RuntimeError(f"markitdown produced empty markdown: {path}")
    return str(text)


def _converted_path(root: Path, doc_id: str) -> Path:
    return ingest_converted_dir(root) / f"{doc_id}.md"


def _study_text(root: Path, doc: dict[str, Any]) -> str:
    """Markdown the agent studies: native file or sidecar cache."""
    if doc.get("native", True):
        path = Path(doc.get("abs") or "")
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    conv = Path(doc["converted"]) if doc.get("converted") else _converted_path(root, doc["id"])
    if conv.is_file():
        return conv.read_text(encoding="utf-8", errors="replace")
    src = Path(doc.get("abs") or "")
    if not src.is_file():
        return ""
    text = convert_to_markdown(src)
    conv.parent.mkdir(parents=True, exist_ok=True)
    conv.write_text(text, encoding="utf-8")
    return text


def _ensure_markdown(root: Path, path: Path, doc_id: str) -> tuple[str, bool, Optional[str], Optional[str]]:
    """Return (markdown, native, converted_path_or_None, error)."""
    if _is_native(path):
        return path.read_text(encoding="utf-8", errors="replace"), True, None, None
    dest = _converted_path(root, doc_id)
    try:
        text = convert_to_markdown(path)
    except Exception as e:
        return "", False, str(dest), str(e)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return text, False, str(dest), None


def _doc_id(rel: str) -> str:
    stem = Path(rel).with_suffix("").as_posix().lower()
    return _SLUG_RE.sub("-", stem).strip("-")[:96] or "doc"


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")[:48] or "note"


def _atomic_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _append_event(root: Path, event: str, **fields: Any) -> None:
    rec = {"ts": time.time(), "event": event, **fields}
    path = ingest_progress_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def _with_lock(root: Path):
    path = ingest_lock_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)

    class _Lock:
        def __enter__(self):
            fcntl.flock(fd, fcntl.LOCK_EX)
            return self

        def __exit__(self, *exc):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    return _Lock()


def chunk_markdown(text: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> list[dict[str, Any]]:
    """Heading-aware reading windows. A window is not a note.

    Split on ATX headings. Preamble before the first heading is its own
    unit. Oversized sections split on blank-line paragraphs. Never mid-line.
    """
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, str, str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    current_id = "_preamble"
    current_path = ""

    def flush():
        body = "".join(buf)
        if body.strip():
            sections.append((current_id, current_path, body))
        buf.clear()

    for line in lines:
        m = _HEADING.match(line.rstrip("\n"))
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = " / ".join(t for _, t in stack)
            current_id = _slug(current_path)
            buf.append(line)
        else:
            buf.append(line)
    flush()

    seen: dict[str, int] = {}
    units: list[dict[str, Any]] = []
    for raw_id, heading, body in sections:
        n = seen.get(raw_id, 0) + 1
        seen[raw_id] = n
        uid = raw_id if n == 1 else f"{raw_id}-{n}"
        if len(body) <= max_chars:
            units.append(_unit(uid, heading, body))
            continue
        paras = re.split(r"\n\s*\n", body)
        acc: list[str] = []
        part = 0
        for para in paras:
            trial = ("\n\n".join(acc + [para])) if acc else para
            if acc and len(trial) > max_chars:
                part += 1
                units.append(_unit(f"{uid}--p{part}", heading, "\n\n".join(acc)))
                acc = [para]
            else:
                acc.append(para)
        if acc:
            part += 1
            pid = uid if part == 1 else f"{uid}--p{part}"
            units.append(_unit(pid, heading, "\n\n".join(acc)))
    return units


def _unit(uid: str, heading: str, text: str) -> dict[str, Any]:
    return {
        "id": uid,
        "heading": heading,
        "hash": _sha256(text),
        "status": "pending",
        "n_candidates": 0,
        "text": text,
    }


def _outline(text: str) -> list[str]:
    return [m.group(2).strip() for m in _HEADING.finditer(text)]


def _rel_to_source(path: Path, source_dir: Path) -> str:
    try:
        return path.resolve().relative_to(source_dir.resolve()).as_posix()
    except ValueError:
        return path.name


def _iter_sources(source_dir: Path, glob: str, exclude: tuple[str, ...], dest: Path) -> list[Path]:
    dest_r = dest.resolve()
    src_r = source_dir.resolve()
    out: list[Path] = []
    for p in sorted(src_r.glob(glob)):
        if not p.is_file() or not _is_source(p):
            continue
        if any(part.startswith(".") for part in p.parts):
            continue
        try:
            p.resolve().relative_to(dest_r)
            continue
        except ValueError:
            pass
        rel = p.relative_to(src_r).as_posix()
        if any(ex and ex in rel for ex in exclude):
            continue
        out.append(p)
    return out


def _doc_path(root: Path, doc_id: str) -> Path:
    return ingest_docs_dir(root) / f"{doc_id}.json"


def _load_doc(root: Path, doc_id: str) -> Optional[dict[str, Any]]:
    return _read_json(_doc_path(root, doc_id))


def _persistable(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    units = []
    for u in doc.get("units") or []:
        u2 = {k: v for k, v in u.items() if k != "text"}
        units.append(u2)
    out["units"] = units
    return out


def _save_doc(root: Path, doc: dict[str, Any]) -> None:
    _atomic_write(_doc_path(root, doc["id"]), _persistable(doc))


def _window_text(text: str, unit_id: str, max_chars: int) -> str:
    for u in chunk_markdown(text, max_chars=max_chars):
        if u["id"] == unit_id:
            return u.get("text") or ""
    return ""



def _load_job(root: Path) -> Optional[dict[str, Any]]:
    return _read_json(ingest_job_path(root))


def _build_doc(path: Path, source_dir: Path, root: Path, *, max_chars: int) -> dict[str, Any]:
    rel = _rel_to_source(path, source_dir)
    doc_id = _doc_id(rel)
    digest = _sha256_file(path)
    text, native, converted, err = _ensure_markdown(root, path, doc_id)
    if err:
        return {
            "id": doc_id,
            "path": rel,
            "abs": str(path.resolve()),
            "sha256": digest,
            "native": native,
            "converted": converted,
            "status": "error",
            "spine": {"claim": "", "outline": [], "skip": []},
            "cursor": 0,
            "units": [],
            "captured": [],
            "error": err,
        }
    units = chunk_markdown(text, max_chars=max_chars)
    return {
        "id": doc_id,
        "path": rel,
        "abs": str(path.resolve()),
        "sha256": digest,
        "native": native,
        "converted": converted,
        "status": "reading" if units else "done",
        "spine": {"claim": "", "outline": _outline(text), "skip": []},
        "cursor": 0,
        "units": units,
        "captured": [],
        "error": None,
    }


def _refresh_doc(doc: dict[str, Any], root: Path, *, max_chars: int) -> dict[str, Any]:
    path = Path(doc["abs"])
    if not path.is_file():
        doc["status"] = "error"
        doc["error"] = "source missing"
        return doc
    digest = _sha256_file(path)
    if digest == doc.get("sha256") and (doc.get("units") or doc.get("status") == "error"):
        return doc
    text, native, converted, err = _ensure_markdown(root, path, doc["id"])
    doc["sha256"] = digest
    doc["native"] = native
    doc["converted"] = converted
    if err:
        doc["status"] = "error"
        doc["error"] = err
        return doc
    new_units = chunk_markdown(text, max_chars=max_chars)
    old = {u["id"]: u for u in doc.get("units", [])}
    for u in new_units:
        prev = old.get(u["id"])
        if prev and prev.get("hash") == u["hash"] and prev.get("status") in ("done", "skipped"):
            u["status"] = prev["status"]
            u["n_candidates"] = prev.get("n_candidates", 0)
    doc["units"] = new_units
    doc.setdefault("spine", {})["outline"] = _outline(text)
    doc["cursor"] = next((i for i, u in enumerate(new_units) if u["status"] == "pending"), len(new_units))
    doc["status"] = "done" if doc["cursor"] >= len(new_units) else "reading"
    doc["error"] = None
    return doc


def _pending_index(doc: dict[str, Any]) -> Optional[int]:
    for i, u in enumerate(doc.get("units", [])):
        if u.get("status") == "pending":
            return i
    return None


def start(
    root: Path,
    source_dir: Path,
    *,
    glob: str = DEFAULT_GLOB,
    exclude: tuple[str, ...] = (),
    max_chars: int = DEFAULT_MAX_CHARS,
    source: Optional[str] = None,
) -> dict[str, Any]:
    """Inventory sources and write per-document state. Idempotent."""
    root = Path(root)
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        return {"ok": False, "err": f"source dir not found: {source_dir}"}
    with _with_lock(root):
        files = _iter_sources(source_dir, glob, exclude, root)
        docs = []
        for path in files:
            rel = _rel_to_source(path, source_dir)
            doc_id = _doc_id(rel)
            existing = _load_doc(root, doc_id)
            digest = _sha256_file(path)
            if existing and existing.get("sha256") == digest:
                doc = existing
            elif existing:
                existing["abs"] = str(path.resolve())
                existing["path"] = rel
                doc = _refresh_doc(existing, root, max_chars=max_chars)
            else:
                doc = _build_doc(path, source_dir, root, max_chars=max_chars)
            _save_doc(root, doc)
            docs.append({"id": doc["id"], "path": doc["path"], "units": len(doc["units"]), "status": doc["status"]})
        job = {
            "from": str(source_dir.resolve()),
            "glob": glob,
            "exclude": list(exclude),
            "max_chars": max_chars,
            "source": source or os.environ.get("ZK_MEMORY_SOURCE") or "",
            "docs": [d["id"] for d in docs],
            "started_ts": time.time(),
        }
        ingest_dir(root).mkdir(parents=True, exist_ok=True)
        _atomic_write(ingest_job_path(root), job)
        _append_event(root, "start", n_docs=len(docs), source_dir=str(source_dir))
    return {"ok": True, "n_docs": len(docs), "docs": docs}


def next_unit(root: Path, *, index: Any = None, limit: int = 5) -> dict[str, Any]:
    """Surface the next pending reading window. Does not write a note."""
    root = Path(root)
    job = _load_job(root)
    if not job:
        return {"ok": False, "done": False, "err": "no ingest job — run ingest start"}
    max_chars = int(job.get("max_chars") or DEFAULT_MAX_CHARS)
    with _with_lock(root):
        for doc_id in job.get("docs", []):
            doc = _load_doc(root, doc_id)
            if not doc:
                continue
            if doc.get("status") == "error":
                continue
            doc = _refresh_doc(doc, root, max_chars=max_chars)
            _save_doc(root, doc)
            if doc.get("status") == "error":
                continue
            idx = _pending_index(doc)
            if idx is None:
                if doc.get("status") != "done":
                    doc["status"] = "done"
                    _save_doc(root, doc)
                continue
            unit = doc["units"][idx]
            text = _window_text(_study_text(root, doc), unit["id"], max_chars)
            topic = unit.get("heading") or Path(doc["path"]).stem
            hits = []
            try:
                hits = corpus.search(topic, root, limit=limit, index=index)
            except Exception:
                hits = []
            payload = {
                "ok": True,
                "done": False,
                "doc": doc_id,
                "path": doc["path"],
                "unit": unit["id"],
                "heading": unit.get("heading", ""),
                "index": idx,
                "n_units": len(doc["units"]),
                "spine": doc.get("spine") or {},
                "text": text,
                "captured": list(doc.get("captured") or []),
                "hits": [
                    {
                        "uuid": h.get("uuid", ""),
                        "title": h.get("title") or h.get("slug", ""),
                        "slug": h.get("slug", ""),
                        "path": h.get("path", ""),
                    }
                    for h in hits
                ],
            }
            _append_event(root, "next", doc=doc_id, unit=unit["id"])
            return payload
    return {"ok": True, "done": True}


def set_spine(root: Path, doc_id: str, *, claim: str = "", skip: Optional[list[str]] = None) -> dict[str, Any]:
    """Agent sets the document claim (optional). Headings stay mechanical."""
    root = Path(root)
    with _with_lock(root):
        doc = _load_doc(root, doc_id)
        if not doc:
            return {"ok": False, "err": f"unknown doc: {doc_id}"}
        doc.setdefault("spine", {})
        if claim:
            doc["spine"]["claim"] = claim
        if skip is not None:
            doc["spine"]["skip"] = list(skip)
        _save_doc(root, doc)
        _append_event(root, "spine", doc=doc_id)
    return {"ok": True, "doc": doc_id, "spine": doc["spine"]}


def accept(
    root: Path,
    *,
    doc_id: str,
    unit_id: str,
    title: str,
    body: str,
    kind: str = "concept",
    slug: Optional[str] = None,
    merge: Optional[str] = None,
    source: Optional[str] = None,
    keep: bool = False,
) -> dict[str, Any]:
    """Place the agent's substance. Mechanism writes or merges; never drafts."""
    root = Path(root)
    if kind not in KINDS:
        return {"ok": False, "err": f"kind must be one of {KINDS}"}
    body = (body or "").strip()
    title = (title or "").strip()
    if not body or not title:
        return {"ok": False, "err": "title and body are required — the agent writes the thought"}
    with _with_lock(root):
        doc = _load_doc(root, doc_id)
        if not doc:
            return {"ok": False, "err": f"unknown doc: {doc_id}"}
        unit = next((u for u in doc["units"] if u["id"] == unit_id), None)
        if not unit:
            return {"ok": False, "err": f"unknown unit: {unit_id}"}
        if unit.get("status") != "pending":
            return {"ok": False, "err": f"unit {unit_id} is {unit.get('status')}, not pending"}
        cite = f"{doc['path']}" + (f"#{unit.get('heading')}" if unit.get("heading") else "")
        if "*Source:" not in body:
            body = f"{body}\n\n*Source: {cite}*"
        job = _load_job(root) or {}
        src = source if source is not None else (job.get("source") or None)
        if merge:
            if kind == "decision":
                return {"ok": False, "err": "decision notes never merge"}
            note = corpus.find_note(merge, root)
            if not note:
                return {"ok": False, "err": f"merge target not found: {merge}"}
            result = corpus.merge(merge, body, root, source=src)
            if not result.get("ok"):
                return {"ok": False, "err": result.get("err") or "merge failed"}
            action = "merged"
            uuid = note.get("uuid") or merge
            path = result.get("path", "")
        else:
            result = corpus.write(slug or _slug(title), title, body, root, source=src)
            if not result.get("ok"):
                return {"ok": False, "err": result.get("err") or "write failed"}
            path = result.get("path", "")
            uuid = result.get("uuid", "")
            if kind and path:
                corpus._ensure_field(Path(path), "kind", kind)
            action = "created"
        unit["n_candidates"] = int(unit.get("n_candidates") or 0) + 1
        doc["captured"].append({
            "title": title,
            "uuid": uuid,
            "kind": kind,
            "unit": unit_id,
            "action": action,
        })
        if not keep:
            unit["status"] = "done"
        idx = _pending_index(doc)
        doc["cursor"] = idx if idx is not None else len(doc["units"])
        if idx is None:
            doc["status"] = "done"
        _save_doc(root, doc)
        _append_event(root, "accept", doc=doc_id, unit=unit_id, action=action, uuid=uuid, keep=keep)
    return {"ok": True, "action": action, "uuid": uuid, "path": path, "doc": doc_id, "unit": unit_id, "keep": keep}


def skip(root: Path, *, doc_id: str, unit_id: str, reason: str = "") -> dict[str, Any]:
    """Agent says this window holds no thought."""
    root = Path(root)
    with _with_lock(root):
        doc = _load_doc(root, doc_id)
        if not doc:
            return {"ok": False, "err": f"unknown doc: {doc_id}"}
        unit = next((u for u in doc["units"] if u["id"] == unit_id), None)
        if not unit:
            return {"ok": False, "err": f"unknown unit: {unit_id}"}
        if unit.get("status") != "pending":
            return {"ok": False, "err": f"unit {unit_id} is {unit.get('status')}, not pending"}
        unit["status"] = "skipped"
        unit["reason"] = reason
        idx = _pending_index(doc)
        doc["cursor"] = idx if idx is not None else len(doc["units"])
        if idx is None:
            doc["status"] = "done"
        _save_doc(root, doc)
        _append_event(root, "skip", doc=doc_id, unit=unit_id, reason=reason)
    return {"ok": True, "doc": doc_id, "unit": unit_id, "reason": reason}


def status(root: Path) -> dict[str, Any]:
    """Fold every per-doc state for an agent check-in."""
    root = Path(root)
    job = _load_job(root)
    if not job:
        return {"ok": False, "err": "no ingest job — run ingest start"}
    docs = []
    n_pending = n_done = n_skipped = n_error = n_notes = 0
    for doc_id in job.get("docs", []):
        doc = _load_doc(root, doc_id)
        if not doc:
            continue
        units = doc.get("units") or []
        pending = sum(1 for u in units if u.get("status") == "pending")
        done = sum(1 for u in units if u.get("status") == "done")
        skipped = sum(1 for u in units if u.get("status") == "skipped")
        n_pending += pending
        n_done += done
        n_skipped += skipped
        n_notes += len(doc.get("captured") or [])
        if doc.get("status") == "error":
            n_error += 1
        docs.append({
            "id": doc_id,
            "path": doc.get("path", ""),
            "status": doc.get("status", ""),
            "pending": pending,
            "done": done,
            "skipped": skipped,
            "n_units": len(units),
            "n_captured": len(doc.get("captured") or []),
            "cursor": doc.get("cursor", 0),
            "error": doc.get("error"),
        })
    last = None
    ppath = ingest_progress_path(root)
    if ppath.is_file():
        try:
            lines = ppath.read_text(encoding="utf-8").splitlines()
            if lines:
                last = json.loads(lines[-1])
        except (OSError, json.JSONDecodeError):
            last = None
    last_age = None
    if last and last.get("ts"):
        last_age = max(0.0, time.time() - float(last["ts"]))
    return {
        "ok": True,
        "from": job.get("from", ""),
        "n_docs": len(docs),
        "n_pending": n_pending,
        "n_done": n_done,
        "n_skipped": n_skipped,
        "n_error": n_error,
        "n_notes": n_notes,
        "last": last,
        "last_age_s": last_age,
        "docs": docs,
    }


def run_mechanical(root: Path, *, index: Any = None) -> dict[str, Any]:
    """Finish mechanical work and surface the next unit that needs the agent."""
    return next_unit(root, index=index)
