"""zk-memory — CLI over the corpus operations and (with an LLM) the judgment
motions.

Enough to use the library without Hermes. ``--root`` is required (or set
``ZK_MEMORY_ROOT``). The mechanical corpus ops (search/read/write/merge/tend/
list) work with no LLM. The judgment commands (retain, tend-writes, split,
integrate) need an ``StructuredLLM``, built from an OpenAI-compatible chat
endpoint via ``--llm-model/--llm-base/--llm-key`` (or ``ZK_MEMORY_LLM_*`` /
``OPENROUTER_*`` env).

House rule: every function and its configuration is reachable through CLI
arguments — no functionality is library-only.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from zk_memory import list_notes, merge, read, search, tend, write
from zk_memory.corpus import TEND_ACTIONS
from zk_memory.ingest import accept, next_unit, set_spine, skip, start, status as ingest_status_fn
import json as _json
import sys as _sys


def _resolve_root(args) -> Path:
    root = args.root or os.environ.get("ZK_MEMORY_ROOT")
    if not root:
        sys.exit("error: --root required (or set ZK_MEMORY_ROOT)")
    return Path(root)


def _make_llm(args):
    """Build a StructuredLLM from CLI args/env; exits with a clear error if
    an LLM command runs without one configured."""
    from zk_memory.cli.llm import CliLLM, resolve_chat_args

    cfg = resolve_chat_args(args)
    if cfg is None:
        sys.exit(
            "error: this command needs an LLM — pass --llm-model/--llm-base/--llm-key "
            "(or set ZK_MEMORY_LLM_MODEL/BASE/KEY / OPENROUTER_BASE/API_KEY)"
        )
    return CliLLM(**cfg)


def _make_index(args):
    """Vector+lexical hybrid when an embedder is configured; else None."""
    from zk_memory.cli.llm import CliEmbedder, resolve_embed_args
    cfg = resolve_embed_args(args)
    if cfg is None:
        return None
    from zk_memory.indexing import HybridProvider, VectorProvider, get_provider
    backend = getattr(args, "backend", None) or os.environ.get("ZK_MEMORY_BACKEND") or "auto"
    return HybridProvider(VectorProvider(CliEmbedder(**cfg)), get_provider(backend))


def _make_memory(args):
    """Build a Memory (root-bound) with an optional LLM + index backend."""
    from zk_memory import Memory

    llm = None
    from zk_memory.cli.llm import resolve_chat_args
    cfg = resolve_chat_args(args)
    if cfg is not None:
        from zk_memory.cli.llm import CliLLM
        llm = CliLLM(**cfg)
    backend = getattr(args, "backend", None) or os.environ.get("ZK_MEMORY_BACKEND")
    index = _make_index(args)
    return Memory(root=_resolve_root(args), llm=llm, backend=backend or "auto", index=index)


def _cmd_search(args) -> int:
    from zk_memory.indexing import EmbedderMismatch
    index = _make_index(args)
    rebuild = bool(getattr(args, "rebuild_index", False))
    try:
        hits = search(
            args.query,
            _resolve_root(args),
            limit=args.limit,
            backend=args.backend,
            index=index,
            rebuild_index=rebuild,
        )
    except EmbedderMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not hits:
        print(f"no notes found for {args.query!r}")
        return 1
    print(f"Found {len(hits)} note(s) for {args.query!r}:")
    for h in hits:
        title = h.get("title") or h.get("slug", "?")
        snippet = (h.get("snippet") or "").strip()
        print(f"- {title}  ({h.get('path', '')})  [ref: {h.get('uuid') or h.get('slug')}]")
        if snippet:
            print(f"    {snippet[:160]}")
    return 0


def _cmd_read(args) -> int:
    result = read(args.ref, _resolve_root(args))
    if not result["found"]:
        print(f"no note found for ref {args.ref!r}")
        return 1
    note = result["note"]
    print(f"# {note.get('title', note.get('slug'))}  [{note.get('uuid', '')}]  ({note.get('path')})")
    print()
    print(note.get("body", "").strip())
    if result["links"]:
        print()
        print("links:")
        for l in result["links"]:
            mark = "->" if l["resolved"] else "x"
            print(f"  {mark} {l['label']} -> {l['ref']}" + (f" ({l['title']})" if l["resolved"] else " (missing)"))
    return 0


def _cmd_write(args) -> int:
    result = write(args.slug, args.title, args.body, _resolve_root(args))
    if result.get("ok"):
        print(f"zettel written: {result['path']}  uuid={result.get('uuid', '')}")
        return 0
    print(f"error: {result.get('err', 'write failed')}")
    return 1


def _cmd_merge(args) -> int:
    result = merge(args.ref, args.fragment, _resolve_root(args))
    if result.get("ok"):
        print(f"merged into: {result['path']}")
        return 0
    print(f"error: {result.get('err', 'merge failed')}")
    return 1


def _cmd_tend(args) -> int:
    if args.action not in TEND_ACTIONS:
        print(f"error: action must be one of {', '.join(TEND_ACTIONS)}")
        return 2
    extra = ("--write",) if args.write else ()
    result = tend(args.action, _resolve_root(args), *extra)
    head = "ok" if result.get("ok") else "FAILED"
    out = result.get("output") or result.get("err") or ""
    print(f"zk_tend {args.action}: {head}")
    print(out.strip()[:1000])
    return 0 if result.get("ok") else 1


def _cmd_retain(args) -> int:
    """Retain one turn (distill -> merge|create) using the configured LLM."""
    m = _make_memory(args)
    labels = m.retain_turn(args.user, args.assistant, source=args.source)
    if not labels:
        print("retained: nothing")
        return 0
    print("retained:")
    for label in labels:
        print(f"- {label}")
    return 0


def _cmd_tend_writes(args) -> int:
    m = _make_memory(args)
    results = m.tend_writes(limit=args.limit, split_sweep=args.split_sweep, source=args.source)
    if not results:
        print("tend-writes: no candidates / no LLM")
        return 0
    for r in results:
        action = r.get("action")
        if action == "merged":
            print(f"- {r.get('slug')}: MERGED into {r.get('target')}")
        elif action == "linked":
            print(f"- {r.get('slug')}: linked -> {len(r.get('links', []))} note(s)")
        elif action == "split":
            print(f"- {r.get('slug')}: SPLIT -> parent {r.get('parent')}, {len(r.get('children', []))} child(ren)")
        else:
            print(f"- {r.get('slug')}: {action}")
    return 0


def _cmd_split(args) -> int:
    """De-merge one note into a summary parent + atomic children (Z12)."""
    m = _make_memory(args)
    out = m.split_note(args.ref, source=args.source, max_fragments=args.max_fragments)
    action = out.get("action")
    if action == "split":
        print(f"split: parent={out.get('parent')} children={len(out.get('children', []))}")
        return 0
    if action == "not_split":
        print(f"not split: {out.get('ref')} (judge declined or missing)")
        return 0
    print(f"error: {out.get('err', 'split failed')}")
    return 1


def _cmd_integrate(args) -> int:
    """The careful write: merge into the right existing note, else create."""
    m = _make_memory(args)
    out = m.integrate(
        args.content,
        topic=args.topic,
        kind=args.kind,
        title=args.title,
        slug=args.slug,
        choice=args.choice,
        rationale=args.rationale,
        source=args.source,
    )
    action = out.get("action")
    if action == "merged":
        print(f"merged into: {out.get('target')}")
        return 0
    if action == "created":
        print(f"created: {out.get('path')}  uuid={out.get('uuid', '')}")
        return 0
    print(f"error: {out.get('err', 'integrate failed')}")
    return 1


def _cmd_split_candidates(args) -> int:
    from zk_memory.tend import split_candidates
    cands = split_candidates(_resolve_root(args), top=args.top)
    if not cands:
        print("(no split candidates)")
        return 0
    for c in cands:
        print(f"{c['slug']:40} {c['size']:>8} bytes  [ref: {c['ref']}]")
    return 0


def _cmd_list(args) -> int:
    notes = list_notes(_resolve_root(args))
    if not notes:
        print("(empty corpus)")
        return 0
    for n in notes:
        print(f"{n['slug']:40} {n['title']}  [{n['uuid']}]")
    return 0


def _add_llm_args(parser, *, require=False) -> None:
    """Add shared LLM endpoint args. When ``require`` is set the command
    needs an LLM (its handler exits if none resolves)."""
    parser.add_argument("--llm-model", default=None, help="Chat model id for LLM-backed commands.")
    parser.add_argument("--llm-base", default=None, help="Chat endpoint base URL (or OPENROUTER_BASE).")
    parser.add_argument("--llm-key", default=None, help="Chat API key (or OPENROUTER_API_KEY).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zk-memory", description="Zettelkasten memory operations.")
    parser.add_argument("--root", help="Corpus directory (or set ZK_MEMORY_ROOT).")
    parser.add_argument("--embed-model", default=None,
                        help="Embedding model id (or ZK_MEMORY_EMBED_MODEL). Pins the FAISS index.")
    parser.add_argument("--embed-base", default=None,
                        help="Embeddings endpoint base URL (or ZK_MEMORY_EMBED_BASE / OPENROUTER_BASE).")
    parser.add_argument("--embed-key", default=None,
                        help="Embeddings API key (or ZK_MEMORY_EMBED_KEY / OPENROUTER_API_KEY).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search", help="Full-text search the corpus.")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--backend", default=None,
                   help="Recall engine: auto|rg|fts (or a registered name). "
                        "Defaults to $ZK_MEMORY_BACKEND, else auto.")
    p.add_argument("--rebuild-index", action="store_true",
                   help="Replace the pinned FAISS index (required to change embedder/dims).")
    p.set_defaults(func=_cmd_search)

    p = sub.add_parser("read", help="Read one note by uuid / slug / path.")
    p.add_argument("ref")
    p.set_defaults(func=_cmd_read)

    p = sub.add_parser("write", help="Author a new zettel.")
    p.add_argument("slug")
    p.add_argument("title")
    p.add_argument("body")
    p.set_defaults(func=_cmd_write)

    p = sub.add_parser("merge", help="Append a fragment to an existing note.")
    p.add_argument("ref")
    p.add_argument("fragment")
    p.set_defaults(func=_cmd_merge)

    p = sub.add_parser(
        "tend",
        help="Run a linlink maintenance action (repair/check/mint/robustify).",
    )
    p.add_argument("action")
    p.add_argument(
        "--write",
        action="store_true",
        help="Apply mint/repair/robustify (default is a dry run).",
    )
    p.set_defaults(func=_cmd_tend)

    p = sub.add_parser("retain", help="Retain one turn (distill -> merge|create). Requires an LLM.")
    p.add_argument("user", help="The user turn text.")
    p.add_argument("assistant", help="The assistant turn text.")
    p.add_argument("--source", default=None, help="Host/agent attribution.")
    _add_llm_args(p)
    p.set_defaults(func=_cmd_retain)

    p = sub.add_parser("integrate", help="Careful write: merge into the right note, else create. Requires an LLM.")
    p.add_argument("content", help="The atomic memory content.")
    p.add_argument("--topic", required=True, help="Topic for the merge search.")
    p.add_argument("--kind", default="concept", choices=["concept", "entity_update", "decision"])
    p.add_argument("--title", default=None, help="Title if created.")
    p.add_argument("--slug", default=None, help="Slug if created.")
    p.add_argument("--choice", default=None, help="For kind=decision: the choice.")
    p.add_argument("--rationale", default=None, help="For kind=decision: the rationale.")
    p.add_argument("--source", default=None, help="Host/agent attribution.")
    _add_llm_args(p)
    p.set_defaults(func=_cmd_integrate)

    p = sub.add_parser("tend-writes", help="Gardener pass: reconcile recent writes (merge/link/split). Requires an LLM.")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--split-sweep", type=int, default=0,
                   help="Split the top N mechanical-sweep candidates (Z12).")
    p.add_argument("--source", default=None, help="Host/agent attribution.")
    _add_llm_args(p)
    p.set_defaults(func=_cmd_tend_writes)

    p = sub.add_parser("split", help="De-merge one biography note into a parent + atomic children (Z12). Requires an LLM.")
    p.add_argument("ref", help="The note to split (uuid / slug / path).")
    p.add_argument("--max-fragments", type=int, default=4)
    p.add_argument("--source", default=None, help="Host/agent attribution.")
    _add_llm_args(p)
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("split-candidates", help="List notes that need splitting (mechanical sweep, no LLM).")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=_cmd_split_candidates)

    p = sub.add_parser("list", help="List every note in the corpus.")
    p.set_defaults(func=_cmd_list)

    ing = sub.add_parser("ingest", help="Agent-driven source study (library never authors prose).")
    ing_sub = ing.add_subparsers(dest="ingest_cmd", required=True)

    p = ing_sub.add_parser("start", help="Inventory a source tree into per-doc state.")
    p.add_argument("--from", dest="source_dir", required=True, help="Directory of sources (.md or convertible).")
    p.add_argument("--glob", default="**/*")
    p.add_argument("--exclude", action="append", default=[], help="Skip relative paths containing this string.")
    p.add_argument("--max-chars", type=int, default=12000)
    p.add_argument("--source", default=None, help="Host/agent attribution.")
    p.set_defaults(func=_cmd_ingest_start)

    p = ing_sub.add_parser("next", help="Surface the next reading window for the agent.")
    p.add_argument("--json", action="store_true")
    p.add_argument("--limit", type=int, default=5, help="How many live-web hits to show.")
    p.set_defaults(func=_cmd_ingest_next)

    p = ing_sub.add_parser("run", help="Mechanical catch-up; stop at the next unit that needs the agent.")
    p.add_argument("--json", action="store_true")
    p.add_argument("--limit", type=int, default=5)
    p.set_defaults(func=_cmd_ingest_next)

    p = ing_sub.add_parser("accept", help="Place the agent's thought (write or merge).")
    p.add_argument("--doc", required=True)
    p.add_argument("--unit", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--body", required=True, help="The thought in the agent's words. '-' reads stdin.")
    p.add_argument("--kind", default="concept", choices=["concept", "entity_update", "decision"])
    p.add_argument("--slug", default=None)
    p.add_argument("--merge", default=None, help="Existing note uuid/slug to append into.")
    p.add_argument("--keep", action="store_true", help="Keep this window open for another thought.")
    p.add_argument("--source", default=None)
    p.set_defaults(func=_cmd_ingest_accept)

    p = ing_sub.add_parser("skip", help="This window holds no thought.")
    p.add_argument("--doc", required=True)
    p.add_argument("--unit", required=True)
    p.add_argument("--reason", default="")
    p.set_defaults(func=_cmd_ingest_skip)

    p = ing_sub.add_parser("status", help="Check-in: per-doc cursors and counts.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_ingest_status)

    p = ing_sub.add_parser("spine", help="Set this document's claim (agent voice).")
    p.add_argument("--doc", required=True)
    p.add_argument("--claim", default="")
    p.add_argument("--skip", action="append", default=None, help="Section the agent will not zettel.")
    p.set_defaults(func=_cmd_ingest_spine)

    return parser


def _cmd_ingest_start(args) -> int:
    result = start(
        _resolve_root(args),
        Path(args.source_dir),
        glob=args.glob,
        exclude=tuple(args.exclude or ()),
        max_chars=args.max_chars,
        source=args.source,
    )
    if not result.get("ok"):
        print(f"error: {result.get('err')}")
        return 1
    print(f"ingest start: {result['n_docs']} document(s)")
    for d in result.get("docs") or []:
        print(f"  {d['id']}  {d['path']}  {d['units']} units  [{d['status']}]")
    return 0


def _cmd_ingest_next(args) -> int:
    result = next_unit(_resolve_root(args), limit=args.limit, index=_make_index(args))
    if args.json:
        print(_json.dumps(result, indent=2))
        return 0 if result.get("ok") else 1
    if not result.get("ok"):
        print(f"error: {result.get('err')}")
        return 1
    if result.get("done"):
        print("ingest: done — no pending units")
        return 0
    print(f"doc  {result['doc']}  ({result['path']})")
    print(f"unit {result['unit']}  [{result['index']+1}/{result['n_units']}]  {result.get('heading') or ''}")
    claim = (result.get("spine") or {}).get("claim") or ""
    if claim:
        print(f"claim {claim}")
    captured = result.get("captured") or []
    if captured:
        print("captured from this document:")
        for c in captured:
            print(f"  - {c.get('title')}  [{c.get('uuid','')}]")
    hits = result.get("hits") or []
    if hits:
        print("live web hits (pass --merge UUID to fold into one):")
        for h in hits:
            print(f"  - {h.get('title')}  [{h.get('uuid') or h.get('slug')}]")
    print()
    print(result.get("text") or "")
    print()
    print("then: zk-memory ingest accept --doc ... --unit ... --title ... --body ...")
    print("  or: zk-memory ingest skip --doc ... --unit ... --reason ...")
    return 0


def _cmd_ingest_accept(args) -> int:
    body = args.body
    if body == "-":
        body = _sys.stdin.read()
    result = accept(
        _resolve_root(args),
        doc_id=args.doc,
        unit_id=args.unit,
        title=args.title,
        body=body,
        kind=args.kind,
        slug=args.slug,
        merge=args.merge,
        source=args.source,
        keep=args.keep,
    )
    if not result.get("ok"):
        print(f"error: {result.get('err')}")
        return 1
    print(f"ingest {result['action']}: {result.get('path','')}  uuid={result.get('uuid','')}")
    return 0


def _cmd_ingest_skip(args) -> int:
    result = skip(_resolve_root(args), doc_id=args.doc, unit_id=args.unit, reason=args.reason)
    if not result.get("ok"):
        print(f"error: {result.get('err')}")
        return 1
    print(f"ingest skip: {result['doc']} {result['unit']}")
    return 0


def _cmd_ingest_status(args) -> int:
    result = ingest_status_fn(_resolve_root(args))
    if args.json:
        print(_json.dumps(result, indent=2))
        return 0 if result.get("ok") else 1
    if not result.get("ok"):
        print(f"error: {result.get('err')}")
        return 1
    print(
        f"ingest {result['n_docs']} docs  "
        f"pending={result['n_pending']} done={result['n_done']} "
        f"skipped={result['n_skipped']} notes={result['n_notes']}"
    )
    age = result.get("last_age_s")
    if age is not None:
        print(f"last event {int(age)}s ago: {(result.get('last') or {}).get('event')}")
    for d in result.get("docs") or []:
        print(
            f"  {d['id']}  {d['pending']}/{d['n_units']} pending  "
            f"captured={d['n_captured']}  [{d['status']}]"
        )
    return 0


def _cmd_ingest_spine(args) -> int:
    result = set_spine(_resolve_root(args), args.doc, claim=args.claim, skip=args.skip)
    if not result.get("ok"):
        print(f"error: {result.get('err')}")
        return 1
    print(f"ingest spine: {result['doc']}")
    return 0



def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())