---
name: zettelkasten-authoring
description: >-
  Author a zettel in a zk-memory corpus. One thought, own words,
  YYYYMMDD-slug.md, uuid minted by linlink, closed kind set, merge vs
  create. Use when writing a note, ingest accept, or zk-memory write.
---

# zettelkasten-authoring

The method (atomic notes, own words, plain-markdown links) is
[zettelkasten.de](https://zettelkasten.de). This file is what **this
library** requires on top. Repo `AGENTS.md` is the rest of the contract.

## Form

`YYYYMMDD-slug.md`, flat in the corpus root. Uuid is minted (`zk-memory
tend mint --write` / linlink) — never hand-written. Links are
`[label](slug.md)`, never `[[wiki]]`. One thought.

`zk-memory write <slug> <title> <body>` creates a note. It does not
take `--kind`. Kind is set on `ingest accept` and `integrate`.

## Kind (closed)

`concept` | `entity_update` | `decision`. Nothing else. Kind drives
one structural decision: may this note merge?

- **concept** — evergreen idea. New note, or merge only into the *same*
  entity if a later window is truly the same thought.
- **entity_update** — a fact that would be a useless orphan. `--merge
  UUID` / `zk-memory merge <ref> <fragment>`. Never a new note.
- **decision** — a dated commitment. Always a standalone note. Never
  merges.

Library merit: **prefer create**. A missed merge is duplication; a
wrong merge pollutes. Ingest `entity_update` is the exception — it
*must* name a fetched entity.

## Ingest vs write vs integrate

| Motion | Who drafts | Kind / merge |
|---|---|---|
| `ingest accept` | you (Z13) | `--kind`, `--merge`, `--keep` |
| `write` | you | new note, no kind flag |
| `integrate` / `retain` | injected LLM | careful merge-or-create |

Do not use `retain` to draft an ingest body.

Search before you write (`zk-memory search`). A top hit on the corpus
identity note is not a merge target — merge into the *thought*.
