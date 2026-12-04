import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "install_repo_search.py"
# Where the installer puts the script in the target fixture's repo, by default.
INSTALLED = Path("skills") / "notes-repo-search" / "repo_search.py"


def git(repo: Path, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def install(*args, check=True):
    r = subprocess.run([sys.executable, str(INSTALLER), *map(str, args)], capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stderr
    return r


def run_script(script: Path, cache: Path, *args, **env):
    """Run an installed repo_search.py with its own cache and no gh on PATH, so no token is found."""
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True,
                          env={"REPO_SEARCH_CACHE": str(cache), "PATH": "", **env})


@pytest.fixture
def target(tmp_path):
    repo = tmp_path / "notes"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "remote", "add", "origin", "git@github.com:someone/notes-repo.git")
    (repo / "docs").mkdir()
    (repo / "docs" / "Widget Pricing.md").write_text(
        "---\naliases: [WP]\n---\n\n# Widget Pricing\n\nThe widget costs twelve dollars.\n")
    (repo / ".gitignore").write_text("node_modules/\n")
    return repo
