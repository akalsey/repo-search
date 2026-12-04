"""Tests for install_repo_search.py and the per-repo config in repo_search.py.

Run: uv run --with pytest --with numpy pytest tests/
The tests never load the embedding model: fastembed isn't installed in the test
environment, so repo_search.py falls back to keyword search.
"""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from conftest import INSTALLED, INSTALLER, ROOT as SKILL, git, install, run_script


def load_installer():
    spec = importlib.util.spec_from_file_location("install_repo_search", INSTALLER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_installs_files(target):
    install(target)  # content dir defaults to docs
    skill = target / "skills" / "notes-repo-search"
    assert (skill / "repo_search.py").read_text() == (SKILL / "repo_search.py").read_text()
    cfg = json.loads((skill / "repo_search.json").read_text())
    assert cfg["repo"] == "someone/notes-repo" and cfg["content_dir"] == "docs"
    assert cfg["smoke_queries"] == [] and cfg["name"] == "notes-repo-search"
    skill_md = (skill / "SKILL.md").read_text()
    assert skill_md.startswith("---\nname: notes-repo-search\n")
    assert "someone/notes-repo" in skill_md
    wf = (target / ".github" / "workflows" / "repo-search-index.yml").read_text()
    assert '"docs/**"' in wf and "skills/notes-repo-search/repo_search.py" in wf
    ignore = (target / ".gitignore").read_text().splitlines()
    assert ignore[0] == "node_modules/"
    assert {"repo-search-index.sqlite", ".repo-search-cache/", ".repo-search/"} <= set(ignore)


@pytest.mark.parametrize("url", [
    "git@github.com:someone/notes-repo.git",
    "https://github.com/someone/notes-repo.git",
    "https://github.com/someone/notes-repo",
    "ssh://git@github.com/someone/notes-repo.git",
])
def test_repo_from_remote(url):
    assert load_installer().repo_from_url(url) == "someone/notes-repo"


def test_explicit_options(target):
    install(target, "--content-dir", "docs", "--repo", "other/thing",
            "--skill-dir", "tools/find", "--skill-name", "find-notes")
    skill = target / "tools" / "find"
    assert json.loads((skill / "repo_search.json").read_text())["repo"] == "other/thing"
    assert (skill / "SKILL.md").read_text().startswith("---\nname: find-notes\n")


def test_rerun_is_idempotent(target):
    install(target, "--content-dir", "docs")
    before = {p: p.read_bytes() for p in target.rglob("*") if p.is_file() and ".git/" not in str(p)}
    r = install(target, "--content-dir", "docs")
    after = {p: p.read_bytes() for p in target.rglob("*") if p.is_file() and ".git/" not in str(p)}
    assert before == after
    assert "unchanged" in r.stdout


def test_rerun_reuses_recorded_settings(target):
    install(target, "--content-dir", "docs", "--smoke-query", "widget price")
    skill = target / "skills" / "notes-repo-search"
    assert json.loads((skill / "repo_search.json").read_text())["smoke_queries"] == ["widget price"]
    r = install(target)  # an upgrade needs no flags
    assert "unchanged  .github/workflows/repo-search-index.yml" in r.stdout
    assert "'widget price'" in (target / ".github" / "workflows" / "repo-search-index.yml").read_text()


def test_refuses_to_overwrite_changed_file_without_force(target):
    install(target, "--content-dir", "docs")
    wf = target / ".github" / "workflows" / "repo-search-index.yml"
    wf.write_text("# edited by hand\n")
    r = install(target, "--content-dir", "docs", check=False)
    assert r.returncode != 0 and "repo-search-index.yml" in r.stderr
    assert wf.read_text() == "# edited by hand\n"
    install(target, "--content-dir", "docs", "--force")
    assert wf.read_text() != "# edited by hand\n"


def test_dry_run_writes_nothing(target):
    install(target, "--content-dir", "docs", "--dry-run")
    assert not (target / "skills").exists()
    assert (target / ".gitignore").read_text() == "node_modules/\n"


def test_missing_content_dir_fails(target):
    r = install(target, "--content-dir", "nope", check=False)
    assert r.returncode != 0 and "nope" in r.stderr


def run_search(script: Path, cache: Path, *args):
    r = run_script(script, cache, "search", "--mode", "keyword", *args)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


def test_installed_script_searches_configured_content_dir(target, tmp_path):
    install(target, "--content-dir", "docs")
    out = run_search(target / INSTALLED, tmp_path / "cache",
                     "--offline", "widget pricing")
    results = out["searches"][0]["results"]
    assert results and results[0]["path"] == "docs/Widget Pricing.md"
    assert (target / ".repo-search" / "repo-search-index.sqlite").exists()


def test_index_cache_is_per_repo(target, tmp_path):
    """A synced skill copy (no checkout) reads the index cached under its own repo's name."""
    install(target, "--content-dir", "docs")
    synced = tmp_path / "library" / "notes-repo-search"
    synced.mkdir(parents=True)
    for name in ("repo_search.py", "repo_search.json"):
        (synced / name).write_bytes((target / "skills" / "notes-repo-search" / name).read_bytes())
    cache = tmp_path / "cache"
    index = cache / "indexes" / "someone__notes-repo" / "repo-search-index.sqlite"
    index.parent.mkdir(parents=True)
    r = run_script(target / INSTALLED, tmp_path / "c2", "build", "--keyword-only", "--out", index)
    assert r.returncode == 0, r.stderr
    out = run_search(synced / "repo_search.py", cache, "--offline", "widget")
    assert out["searches"][0]["results"][0]["path"] == "docs/Widget Pricing.md"


def test_rerun_finds_custom_skill_dir(target):
    install(target, "--content-dir", "docs", "--skill-dir", "tools/find", "--skill-name", "find-notes")
    r = install(target)
    assert not (target / "skills").exists()
    assert "unchanged  tools/find/SKILL.md" in r.stdout


def test_rerun_updates_generated_files_nobody_edited(target):
    install(target, "--content-dir", "docs", "--smoke-query", "first")
    install(target, "--smoke-query", "second")  # the workflow changes; no --force needed
    assert "second" in (target / ".github" / "workflows" / "repo-search-index.yml").read_text()


def test_default_skill_name_is_valid(target):
    git(target, "remote", "set-url", "origin", "https://github.com/someone/My_Notes.github.io.git")
    install(target, "--content-dir", "docs")
    skill = target / "skills" / "my-notes-github-io-search"
    assert (skill / "SKILL.md").read_text().startswith("---\nname: my-notes-github-io-search\n")


def test_missing_config_is_an_error(tmp_path):
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "repo_search.py").write_bytes((SKILL / "repo_search.py").read_bytes())
    r = run_script(loose / "repo_search.py", tmp_path / "cache", "info")
    assert r.returncode == 2 and "repo_search.json" in r.stdout


def workflow(target: Path) -> str:
    return (target / ".github" / "workflows" / "repo-search-index.yml").read_text()


def test_workflow_builds_on_the_published_index(target):
    install(target)
    wf = workflow(target)
    assert "gh release download repo-search-index" in wf and "--base base.sqlite" in wf


def test_issues_flag_adds_issue_triggers(target):
    install(target)
    assert "issue_comment" not in workflow(target)
    install(target, "--issues")
    skill = target / "skills" / "notes-repo-search"
    assert json.loads((skill / "repo_search.json").read_text())["issues"] is True
    wf = workflow(target)
    for needle in ("issues:\n    types:", "issue_comment:", "schedule:", "issues: read", "--refresh-issue"):
        assert needle in wf, needle
    assert "issues" in (skill / "SKILL.md").read_text().split("---")[1]  # mentioned in the description


def test_rerun_keeps_issues_setting(target):
    install(target, "--issues")
    install(target)
    assert "issue_comment:" in workflow(target)
    install(target, "--no-issues")
    assert "issue_comment:" not in workflow(target)


def test_old_schema_index_is_searchable_outside_a_checkout(target, tmp_path):
    """A published index from before issues (schema 1) still answers keyword searches."""
    install(target)
    cache = tmp_path / "cache"
    index = cache / "indexes" / "someone__notes-repo" / "repo-search-index.sqlite"
    index.parent.mkdir(parents=True)
    r = run_script(target / INSTALLED, tmp_path / "c2", "build", "--keyword-only", "--out", index)
    assert r.returncode == 0, r.stderr
    with sqlite3.connect(index) as db:
        for col in ("type", "url", "state"):
            db.execute(f"ALTER TABLE chunks DROP COLUMN {col}")
        db.execute("DROP TABLE issues")
        db.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    synced = tmp_path / "library" / "notes-repo-search"
    synced.mkdir(parents=True)
    for name in ("repo_search.py", "repo_search.json"):
        (synced / name).write_bytes((target / INSTALLED.parent / name).read_bytes())
    out = run_search(synced / "repo_search.py", cache, "--offline", "widget")
    assert out["searches"][0]["results"][0]["path"] == "docs/Widget Pricing.md"


def test_synced_copy_with_repo_root_content_dir_is_not_a_checkout(target, tmp_path):
    """With content_dir ".", a copy outside the repo must not index its own folder over the published pages."""
    install(target, "--content-dir", ".")
    cache = tmp_path / "cache"
    index = cache / "indexes" / "someone__notes-repo" / "repo-search-index.sqlite"
    index.parent.mkdir(parents=True)
    r = run_script(target / INSTALLED, tmp_path / "c2", "build", "--keyword-only", "--out", index)
    assert r.returncode == 0, r.stderr
    synced = tmp_path / "library" / "notes-repo-search"
    synced.mkdir(parents=True)
    for name in ("repo_search.py", "repo_search.json", "SKILL.md"):
        (synced / name).write_bytes((target / INSTALLED.parent / name).read_bytes())
    out = run_search(synced / "repo_search.py", cache, "--offline", "widget")
    assert out["searches"][0]["results"][0]["path"] == "docs/Widget Pricing.md"
