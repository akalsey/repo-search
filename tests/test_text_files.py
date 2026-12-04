"""Tests for indexing text files other than markdown.

Run: uv run --with pytest --with numpy pytest tests/
"""
import json
from pathlib import Path

from conftest import INSTALLED, install, run_script


def installed(target: Path) -> Path:
    install(target)
    return target / INSTALLED


def search(script: Path, tmp_path: Path, *args) -> list[dict]:
    r = run_script(script, tmp_path / "cache", "search", "--mode", "keyword", "--offline", "-k", "20", *args)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)["searches"][0]["results"]


def test_common_text_formats_are_indexed(target, tmp_path):
    docs = target / "docs"
    for name in ("notes.txt", "guide.rst", "manual.adoc", "plan.org", "page.markdown", "intro.mdx"):
        (docs / name).write_text(f"The aardvark appears in {name}.\n")
    script = installed(target)
    paths = {r["path"] for r in search(script, tmp_path, "aardvark")}
    assert paths == {f"docs/{n}" for n in
                     ("notes.txt", "guide.rst", "manual.adoc", "plan.org", "page.markdown", "intro.mdx")}


def test_other_files_are_ignored(target, tmp_path):
    docs = target / "docs"
    (docs / "image.png").write_bytes(b"\x89PNG aardvark \x00\xff")
    (docs / "script.py").write_text("# aardvark\n")
    (docs / "data.json").write_text('{"animal": "aardvark"}')
    assert search(installed(target), tmp_path, "aardvark") == []


def test_plain_text_hash_lines_are_not_headings(target, tmp_path):
    (target / "docs" / "log.txt").write_text("# 2026-01-02 aardvark sighting\n\nSaw one near the river.\n")
    hit = search(installed(target), tmp_path, "aardvark")[0]
    assert hit["path"] == "docs/log.txt" and hit["heading"] == "" and hit["title"] == "log"
    assert "# 2026-01-02" in hit["snippet"]


def test_undecodable_bytes_do_not_break_indexing(target, tmp_path):
    (target / "docs" / "legacy.txt").write_bytes("caf\xe9 aardvark\n".encode("latin-1"))
    assert search(installed(target), tmp_path, "aardvark")[0]["path"] == "docs/legacy.txt"
