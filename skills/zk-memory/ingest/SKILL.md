---
name: ingest
description: Drive a zk-memory agent-study ingest cycle — chart first, isolate the corpus, study top-down, write in the being's voice, merge into notes you already wrote. Use when converting a source tree into zettels, starting ingest start/next/accept, building a project-being's memory, or when the user says study/ingest/chart the docs. Triggers: ingest, study this corpus, zk-memory ingest, convert docs to zettels, first-wave notes, .zk_audit.
metadata:
  home: /home/dt/src/witt3rd/zk-memory
  scope: repo
---

# ingest — driving an agent-study cycle

Z13: the library never authors the thought. You do. `AGENTS.md` (Ingest + CLI)
is the mechanism. This skill is the **cycle** — what we learned driving a
real first-pass (spire-project `docs/` → `docs/zk/`, 2026-08-26).

## Gotchas (read before you start)

- **`--embed-model` is a parent flag.** It goes *before* the subcommand:
  `zk-memory --root R --embed-model qwen/qwen3-embedding-4b ingest next`.
  After `search` / `ingest` argparse rejects it.
- **`ingest start` replaces `job.json`.** Only the current `--from/--glob`
  is in the job. Prior docs' cursors stay under `.zk/ingest/docs/` but
  `status` will look like one document. That's fine.
- **Doc id is the relative path slug.** Two files named `AGENTS.md` in
  different dirs both become `agents` and smash captured[]. Glob a *unique*
  name (`--from principles --glob vision.md`), never `--from docs --glob
  '**/AGENTS.md'`.
- **Heading-id skip loops miss.** Unit ids are truncated headings
  (`…-flat-projec-4`), not `Decision`. A `case *decision*` skip-loop will
  skip the only window that mattered (ADRs, protocol §6). If you skip a
  whole file that way, **write/merge by hand and say so**.
- **Live-web hits over-rank the identity note.** After a few waves,
  `continuity` is in everything. Don't `--merge` into it just because it
  ranked first. Merge into the *thought*, not the being.
- **FAISS is not `--backend faiss`.** Inject via `--embed-model` (CLI
  builds Hybrid). Pin lives at `<root>/.zk/index/vector/meta.json`
  (`model` + `dims`). Wrong embedder raises `EmbedderMismatch` unless
  `--rebuild-index`. OpenRouter: `doppler run --project fleet --config
  dev_work --` (key is `OPENROUTER_API_KEY`). No OmniRoute.

## The cycle

```
isolate → chart → one file → next/accept|skip → tend the pin → commit
```

### 1. Isolate

Empty `--root` sibling (or dedicated dir). Sources stay in `--from`.
Ingest never writes into the source tree. Both `.zk/` and `.archive/`
live *inside* the root. For a project-being corpus, **commit the
indices** (FAISS pin is expensive; model+dims must travel with the
notes). Don't gitignore `.zk/index/`.

### 2. Chart before you study

Write `<sources>/.zk_audit.md` (not a source — do not ingest it).
Inventory every file. Order **top-down**:

orientation → what we are (principles) → **who we work with (org)** →
product thesis → conceptual shape → architecture spine → modules →
surfaces → ops.

Skip: `archive/`, `.agent/`, generated (`status.generated.md`,
`ARCH.generated.md`), uncited research, this audit file.

The chart is the authorization to skip. Without it you will study
implementation before vision and write the corpus upside-down.

**Who the notes are for** changes the chart. A project-Spire's org
bios are first-pass, not optional — those people are the room.

### 3. One file per wave

```
zk-memory --root <zk> ingest start --from <dir> --glob <unique-file> --source <being>
```

Then `ingest next` → read the window → `accept` (your prose) or `skip`.
`--keep` for a second thought in the same window. `--merge UUID` for
`entity_update`. `decision` never merges.

**Do not inventory the whole tree.** One file. Tend the pin (one
`search` with `--embed-model`) after the wave so later windows can
hit what you just wrote.

### 4. Write as the being

Own words, one thought per note. Prefer **merge into a note you
already wrote** over a twin. That is the cycle working: past writes
change later writes.

Patterns that stuck:

| Source shape | Note shape |
|---|---|
| A person (org bio) | One entity note + `entity_update` fragments. Through-line, not the CV. |
| A ruling already made | `kind=decision` once; later files confirm via `entity_update`. |
| A merit restated | Merge. Don't mint a second "single source of truth". |
| Destination-state / Trivia / open questions | Skip. Point at the note that already said so. |
| SQL, MIME, ports, Azure SKUs | Skip. Code/ops own them. Frame stays. |
| Heading-only / frontmatter | Skip. |

`--keep` then several `accept`s on one unit beats one bloated note.

### 5. Search is optional mid-wave, required after

You will remember UUIDs. Using them without `next --embed-model` is
fine *if you are sure*. After the wave, one hybrid search to (a)
rebuild the pin incrementally and (b) check the new thought ranks.

Parent flags + Doppler:

```
doppler run --project fleet --config dev_work -- \
  zk-memory --root <zk> --embed-model qwen/qwen3-embedding-4b \
  search "…" --limit 3
```

### 6. Commit the wave

`docs/zk/` (notes + `.zk/index/` + ingest state) in its own commit.
Do not sweep unrelated dirty files. Push when the user says push.

## What good looks like

A later file changes *where the ink goes*, not whether you invent a
new ontology. Vision's "artifacts are projections" absorbs inv 12,
ryan-facing, and canvas cards. Fiduciary-from-the-start is written
once as a decision; strategy only confirms it.

If you finish a module file and created five new notes that restate
principles, you studied upside-down — or you didn't look at the
corpus you already have.

## Don't

- Don't let the LLM draft bodies (`retain` is a different motion).
- Don't `start` two `AGENTS.md`s under one job.
- Don't merge into the identity note because FTS/vector ranked it.
- Don't skip an ADR/`Decision` heading via a glob on the unit id.
- Don't rebuild the FAISS pin with a different model.
- Don't ingest `.zk_audit.md`, archive, or generated status.
