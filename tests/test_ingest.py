"""Agent-driven ingest — mechanism surfaces; agent authors."""

from __future__ import annotations

from pathlib import Path

from zk_memory.ingest import (
    accept,
    chunk_markdown,
    next_unit,
    skip,
    start,
    status,
)


def _src(tmp_path, name="essay.md", text=""):
    d = tmp_path / "src"
    d.mkdir(exist_ok=True)
    p = d / name
    p.write_text(text, encoding="utf-8")
    return d, p


def test_chunk_splits_on_headings():
    units = chunk_markdown("# A\n\none\n\n# B\n\ntwo\n")
    assert [u["id"] for u in units] == ["a", "b"]
    assert "one" in units[0]["text"]
    assert "two" in units[1]["text"]


def test_chunk_preamble_and_oversized_paragraphs():
    units = chunk_markdown("intro para\n\n# Big\n\n" + ("word\n\n" * 20), max_chars=40)
    assert units[0]["id"] == "_preamble"
    assert any("--p" in u["id"] for u in units)


def test_start_and_next_surface_unit(tmp_path):
    src, _ = _src(tmp_path, text="# Claim\n\nA long argument about reward.\n")
    root = tmp_path / "zk"
    started = start(root, src)
    assert started["ok"] and started["n_docs"] == 1
    nxt = next_unit(root)
    assert nxt["ok"] and not nxt["done"]
    assert nxt["unit"]
    assert "reward" in nxt["text"]
    assert nxt["captured"] == []


def test_accept_creates_note_in_agent_voice(tmp_path):
    src, _ = _src(tmp_path, text="# Reward\n\nClosed systems cannot audit themselves.\n")
    root = tmp_path / "zk"
    start(root, src)
    nxt = next_unit(root)
    result = accept(
        root,
        doc_id=nxt["doc"],
        unit_id=nxt["unit"],
        title="A closed system cannot audit its reward",
        body="The audit must come from outside. That is the whole game.",
        kind="concept",
    )
    assert result["ok"] and result["action"] == "created"
    notes = list((root).glob("*.md"))
    assert len(notes) == 1
    text = notes[0].read_text()
    assert "The audit must come from outside" in text
    assert "*Source:" in text
    nxt2 = next_unit(root)
    assert nxt2.get("done") is True


def test_accept_merge_and_skip(tmp_path):
    src, _ = _src(
        tmp_path,
        text="# One\n\nfirst section\n\n# Two\n\nsecond section\n",
    )
    root = tmp_path / "zk"
    start(root, src)
    first = next_unit(root)
    created = accept(
        root,
        doc_id=first["doc"],
        unit_id=first["unit"],
        title="First thought",
        body="I think this is the claim.",
    )
    second = next_unit(root)
    merged = accept(
        root,
        doc_id=second["doc"],
        unit_id=second["unit"],
        title="Same claim later",
        body="The later section is the same thought.",
        merge=created["uuid"],
    )
    assert merged["ok"] and merged["action"] == "merged"
    body = Path(merged["path"]).read_text()
    assert "later section is the same thought" in body
    assert next_unit(root).get("done") is True


def test_skip_advances(tmp_path):
    src, _ = _src(tmp_path, text="# Map\n\njust a table of contents\n\n# Real\n\nan idea\n")
    root = tmp_path / "zk"
    start(root, src)
    nxt = next_unit(root)
    assert nxt["heading"] == "Map"
    skipped = skip(root, doc_id=nxt["doc"], unit_id=nxt["unit"], reason="toc")
    assert skipped["ok"]
    nxt2 = next_unit(root)
    assert nxt2["heading"] == "Real"


def test_keep_allows_second_thought(tmp_path):
    src, _ = _src(tmp_path, text="# Dense\n\ntwo ideas live here\n")
    root = tmp_path / "zk"
    start(root, src)
    nxt = next_unit(root)
    accept(
        root,
        doc_id=nxt["doc"],
        unit_id=nxt["unit"],
        title="Idea one",
        body="First thought.",
        keep=True,
    )
    still = next_unit(root)
    assert still["unit"] == nxt["unit"]
    accept(
        root,
        doc_id=still["doc"],
        unit_id=still["unit"],
        title="Idea two",
        body="Second thought.",
    )
    assert next_unit(root).get("done") is True
    assert len(list(root.glob("*.md"))) == 2


def test_destination_zk_is_never_a_source(tmp_path):
    root = tmp_path / "zk"
    root.mkdir()
    (root / "already.md").write_text("# Existing\n\nbody\n")
    started = start(root, root)
    assert started["ok"] and started["n_docs"] == 0


def test_status_counts(tmp_path):
    src, _ = _src(tmp_path, text="# A\n\na\n\n# B\n\nb\n")
    root = tmp_path / "zk"
    start(root, src)
    nxt = next_unit(root)
    skip(root, doc_id=nxt["doc"], unit_id=nxt["unit"])
    st = status(root)
    assert st["ok"]
    assert st["n_skipped"] == 1
    assert st["n_pending"] == 1


def test_restart_survives_process(tmp_path):
    src, _ = _src(tmp_path, text="# A\n\na\n\n# B\n\nb\n")
    root = tmp_path / "zk"
    start(root, src)
    nxt = next_unit(root)
    accept(root, doc_id=nxt["doc"], unit_id=nxt["unit"], title="A", body="thought a")
    nxt2 = next_unit(root)
    assert nxt2["heading"] == "B"


def test_cli_ingest_roundtrip(tmp_path, capsys):
    from zk_memory.cli import __main__ as cli

    src, _ = _src(tmp_path, text="# Voice\n\nwhose words\n")
    root = tmp_path / "zk"
    assert cli.main(["--root", str(root), "ingest", "start", "--from", str(src)]) == 0
    capsys.readouterr()
    rc = cli.main(["--root", str(root), "ingest", "next", "--json"])
    assert rc == 0
    import json
    payload = json.loads(capsys.readouterr().out)
    rc = cli.main([
        "--root", str(root), "ingest", "accept",
        "--doc", payload["doc"], "--unit", payload["unit"],
        "--title", "The notes are the being's",
        "--body", "There is no mechanical conversion.",
    ])
    assert rc == 0
    assert cli.main(["--root", str(root), "ingest", "status"]) == 0


def test_html_converts_then_studies(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_convert(path):
        calls["n"] += 1
        return "# Converted\n\nfrom html about reward.\n"

    monkeypatch.setattr("zk_memory.ingest.convert_to_markdown", fake_convert)
    src = tmp_path / "src"
    src.mkdir()
    (src / "paper.html").write_text("<h1>x</h1>", encoding="utf-8")
    root = tmp_path / "zk"
    started = start(root, src)
    assert started["ok"] and started["n_docs"] == 1
    assert started["docs"][0]["status"] != "error"
    nxt = next_unit(root)
    assert "reward" in nxt["text"]
    assert (root / ".zk" / "ingest" / "converted" / f"{started['docs'][0]['id']}.md").is_file()
    start(root, src)
    assert calls["n"] == 1


def test_missing_markitdown_errors_convertible_not_md(tmp_path, monkeypatch):
    def boom(path):
        raise RuntimeError("markitdown not installed — pip install 'zk-memory[markitdown]'")

    monkeypatch.setattr("zk_memory.ingest.convert_to_markdown", boom)
    src = tmp_path / "src"
    src.mkdir()
    (src / "paper.pdf").write_bytes(b"%PDF-fake")
    (src / "note.md").write_text("# Ok\n\nmd still works\n")
    root = tmp_path / "zk"
    started = start(root, src)
    assert started["n_docs"] == 2
    by_id = {d["id"]: d for d in started["docs"]}
    assert any(d["status"] == "error" for d in started["docs"])
    nxt = next_unit(root)
    assert nxt["ok"] and not nxt["done"]
    assert "md still works" in nxt["text"]


def test_unknown_suffix_skipped(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "blob.bin").write_bytes(b"\x00\x01")
    root = tmp_path / "zk"
    started = start(root, src)
    assert started["n_docs"] == 0

