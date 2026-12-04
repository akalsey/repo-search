#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Install the repo-search tooling on a git repo.

Usage:
  install_repo_search.py TARGET [--content-dir docs] [--issues] [--repo OWNER/NAME] [--skill-dir DIR]
                       [--skill-name NAME] [--smoke-query Q ...] [--force] [--dry-run]

Copies repo_search.py (from this folder) into TARGET as a skill, with a repo_search.json
naming the repo and the folder of text files to index, and writes a SKILL.md, the
repo-search-index workflow that builds and publishes the index on every push to main, and the
.gitignore entries for local index files. With --issues, the index also covers the repo's
issues, and the workflow also runs on issue and comment changes. It doesn't commit or push.

Re-running it upgrades repo_search.py. It won't overwrite a file that differs from what it
would write unless given --force.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = "repo_search.py"
CONFIG = "repo_search.json"
# Must match RELEASE_TAG and ASSET in repo_search.py.
TAG = "repo-search-index"
ASSET = f"{TAG}.sqlite"
WORKFLOW_PATH = f".github/workflows/{TAG}.yml"
GITIGNORE = [ASSET, ".repo-search-cache/", ".repo-search/"]
DEFAULT_CONTENT_DIR = "docs"

WORKFLOW = r'''name: __TAG__

# Builds the search index used by __SCRIPT__ and publishes it as the
# __ASSET__ asset on the __TAG__ release. The index never enters git history.
on:
  push:
    branches: [main]
    paths: __PATHS__
  pull_request:
    paths: __PATHS__
__ISSUE_TRIGGERS__  workflow_dispatch:

permissions:
  contents: write
__ISSUE_PERMISSION__
# A newer push supersedes an older one. Other runs aren't cancelled, because a run for a deleted
# or transferred issue carries --refresh-issue, and a later run wouldn't repeat it.
concurrency:
  group: __TAG__-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'push' || github.event_name == 'pull_request' }}

jobs:
  build:
__ISSUE_JOB_IF__    runs-on: ubuntu-latest
    env:
      REPO_SEARCH_CACHE: ${{ github.workspace }}/.repo-search-cache
    steps:
      - uses: actions/checkout@v7

      - uses: astral-sh/setup-uv@v10.4.0
        with:
          cache-dependency-glob: __SCRIPT__

      # Key derived from MODEL and the fastembed pin in __SCRIPT__ by install_repo_search.py.
      - uses: actions/cache@v6
        with:
          path: .repo-search-cache/models
          key: __CACHE_KEY__

      # Building on the published index re-embeds only what changed. The daily scheduled run
      # (with --issues) starts from scratch, which drops anything an incremental run missed.
      - name: Fetch the published index
        if: github.event_name != 'schedule'
        env:
          GH_TOKEN: ${{ github.token }}
        run: gh release download __TAG__ --pattern __ASSET__ --output base.sqlite || true

      - name: Build index
        env:
          GH_TOKEN: ${{ github.token }}
        run: uv run __SCRIPT__ build --out __ASSET__ --base base.sqlite --commit "${{ github.sha }}"__REFRESH__

      - name: Smoke test
        run: |
          uv run __SCRIPT__ search --index __ASSET__ --offline --no-sync -k 3 \
            __QUERIES__ > results.json
          cat results.json
          python3 - <<'PY'
          import json
          d = json.load(open("results.json"))
          assert not d["warnings"], d["warnings"]
          for s in d["searches"]:
              assert __CHECK__, s
          PY

      - name: Publish
        if: github.event_name != 'pull_request'
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          gh release view __TAG__ >/dev/null 2>&1 || gh release create __TAG__ \
            --title "Repo search index" --prerelease --target "${{ github.sha }}" \
            --notes "Built by the __TAG__ workflow. Use __SCRIPT__ to search it."
          gh release upload __TAG__ __ASSET__ --clobber
'''

# Workflow and SKILL.md text that only appears with --issues. Each key is a placeholder; without
# issues, every one of them becomes "".
ISSUE_PARTS = {
    "__ISSUE_TRIGGERS__": """\
  issues:
    types: [opened, edited, deleted, transferred, closed, reopened, labeled, unlabeled]
  issue_comment:
    types: [created, edited, deleted]
  schedule:
    - cron: "17 4 * * *"
""",
    "__ISSUE_PERMISSION__": "  issues: read\n",
    "__ISSUE_JOB_IF__": """\
    # Comments on pull requests also fire issue_comment; they aren't indexed.
    if: github.event_name != 'issue_comment' || !github.event.issue.pull_request
""",
    # The incremental listings never report deletions or transfers, so those issues are refetched whole.
    "__REFRESH__": " ${{ (github.event.action == 'deleted' || github.event.action == 'transferred')"
                   " && format('--refresh-issue {0}', github.event.issue.number) || '' }}",
}
ISSUE_SKILL_TEXT = {
    "issues_desc": " and its GitHub issues",
    "issues_usage": "- `--type page` or `--type issue` limits results to one kind. Issues include their comments; pull requests and bot comments aren't indexed.\n",
    "issues_when": " and whenever an issue or comment changes",
    "issues_output": "\n- For issues, `type` is `issue`, `path` is `#N`, and `url` and `state` are included. Open the issue for the full thread.",
}


SKILL_MD = """\
---
name: {name}
description: Search the markdown and text files in {content_dir}/ of {repo}{issues_desc} by keyword and meaning. Use whenever you need to find what it says about a subject, or need to find the right page before reading or updating it. Prefer this over grepping or writing your own search.
---

# {name}

`repo_search.py`, in this skill's folder, searches the markdown and other text files (.txt, .rst, .adoc, .org) under `{content_dir}/` in {repo}{issues_desc}. It combines keyword search with semantic search from a small local embedding model and prints JSON. `repo_search.json` beside it names the repo and folder.

## Run it

```
uv run <this skill's folder>/repo_search.py search "first phrasing" "second phrasing" -k 5
```

- Pass every phrasing you want in one call. The model loads once per call, so three queries in one call are much faster than three calls.
- `-k` sets results per query (default 5). Results are one per page; add `--chunks` to get every matching section.
- `--mode keyword` skips the model. Use it for exact names and terms when speed matters.
{issues_usage}
Without uv, install the packages once with `pip install fastembed==0.9.1 numpy` and run it with `python3`.

## Where the index comes from

The `repo-search-index` workflow in {repo} rebuilds the index on every push to main that touches `{content_dir}/`{issues_when} and publishes it as an asset on the `repo-search-index` release. The script downloads it, and the embedding model (about 70 MB), into `REPO_SEARCH_CACHE` (default `~/.cache/repo-search`), and only downloads again when a newer index has been published.

To fetch the index, the script needs read access to {repo}. It uses `GH_TOKEN`, then `GITHUB_TOKEN`, then a logged-in `gh`. It only reads. Without access it still searches the cached index and says so in `warnings`.

## Read the output

```json
{{
  "index": {{"commit": "…", "built_at": "…", "model": "BAAI/bge-small-en-v1.5"}},
  "warnings": [],
  "searches": [
    {{"query": "…", "mode": "hybrid", "results": [
      {{"rank": 1, "type": "page", "path": "{content_dir}/Some Page.md", "title": "Some Page",
       "heading": "…", "score": 0.0325, "keyword_rank": 1, "vector_rank": 2, "snippet": "…"}}
    ]}}
  ]
}}
```

- `path` is the page's path in the repo. Read the full page before relying on it; the snippet is only the matching section.{issues_output}
- `mode` is `keyword` when the model couldn't load. `warnings` says why.
- `index.commit` is the commit the index was built from.

## From a checkout

Run `{skill_dir}/repo_search.py` from a checkout of {repo} instead. It also indexes your uncommitted changes, in a private copy under `.repo-search/` that never reaches the shared index.
"""


def repo_from_url(url: str) -> str | None:
    m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$", url.strip())
    return f"{m.group(1)}/{m.group(2)}" if m else None


def origin_repo(target: Path) -> str | None:
    r = subprocess.run(["git", "-C", str(target), "remote", "get-url", "origin"],
                       capture_output=True, text=True)
    return repo_from_url(r.stdout) if r.returncode == 0 else None


def model_cache_key() -> str:
    """The workflow's model cache key, from the model and fastembed pin repo_search.py uses."""
    src = (HERE / SCRIPT).read_text()
    model = re.search(r'^MODEL = "(?:.*/)?([^"]+)"', src, re.M).group(1)
    pin = re.search(r'"fastembed==([^"]+)"', src).group(1)
    return f"repo-search-model-{model}-fastembed-{pin}"


def render_workflow(content_dir: str, skill_dir: str, smoke_queries: list[str], issues: bool) -> str:
    script = f"{skill_dir}/{SCRIPT}"
    paths = [f"{content_dir}/**", script, f"{skill_dir}/{CONFIG}", WORKFLOW_PATH]
    if smoke_queries:
        queries, check = smoke_queries, 's["mode"] == "hybrid" and s["results"]'
    else:  # a fresh repo may have no matching pages yet; only check the model loaded
        queries, check = ["test"], 's["mode"] == "hybrid"'
    out = WORKFLOW
    for token, value in {
        "__SCRIPT__": script, "__CONTENT_DIR__": content_dir, "__PATHS__": json.dumps(paths),
        "__QUERIES__": " ".join(shlex.quote(q) for q in queries), "__CHECK__": check,
        "__CACHE_KEY__": model_cache_key(), "__TAG__": TAG, "__ASSET__": ASSET,
        **{k: v if issues else "" for k, v in ISSUE_PARTS.items()},
    }.items():
        out = out.replace(token, value)
    return out


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def installed_skill_dir(target: Path) -> str | None:
    """Where an earlier install put the skill, read from the workflow it wrote."""
    wf = target / WORKFLOW_PATH
    m = re.search(rf"cache-dependency-glob: (.+)/{re.escape(SCRIPT)}$", wf.read_text(), re.M) if wf.exists() else None
    return m.group(1) if m else None


def with_gitignore(existing: str) -> str:
    lines = existing.splitlines()
    missing = [x for x in GITIGNORE if x not in lines]
    if not missing:
        return existing
    sep = "" if not existing or existing.endswith("\n") else "\n"
    return existing + sep + "\n".join(missing) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Install the repo-search tooling on a git repo.")
    ap.add_argument("target", type=Path, help="the repo checkout to install into")
    ap.add_argument("--content-dir", help=f"folder of text files to index (default {DEFAULT_CONTENT_DIR})")
    ap.add_argument("--issues", action=argparse.BooleanOptionalAction,
                    help="also index the repo's GitHub issues (default: off, or the earlier install's setting)")
    ap.add_argument("--repo", help="GitHub OWNER/NAME that publishes the index (default: from origin)")
    ap.add_argument("--skill-dir", help="where the skill goes, relative to TARGET (default skills/NAME)")
    ap.add_argument("--skill-name", help="skill name (default <repo name>-search)")
    ap.add_argument("--smoke-query", action="append",
                    help="query the workflow's smoke test must find results for (repeatable)")
    ap.add_argument("--force", action="store_true", help="overwrite files that differ")
    ap.add_argument("--dry-run", action="store_true", help="show what would change without writing")
    args = ap.parse_args()

    target = args.target.resolve()
    if not (target / ".git").exists():
        sys.exit(f"{target} is not a git checkout")
    # A rerun (an upgrade) reuses the settings recorded by the last install; flags override them.
    skill_dir = (args.skill_dir or installed_skill_dir(target) or "").strip("/")
    cfg_path = target / skill_dir / CONFIG
    saved = json.loads(cfg_path.read_text()) if skill_dir and cfg_path.exists() else {}
    repo = args.repo or saved.get("repo") or origin_repo(target)
    if not repo or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        sys.exit("can't tell the GitHub repo from origin; pass --repo OWNER/NAME")
    content_dir = args.content_dir or saved.get("content_dir", DEFAULT_CONTENT_DIR)
    if not (target / content_dir).is_dir():
        sys.exit(f"no {content_dir}/ folder in {target}; create it or pass --content-dir")
    smoke = args.smoke_query or saved.get("smoke_queries", [])
    issues = args.issues if args.issues is not None else saved.get("issues", False)
    # Skill names are lowercase letters, digits and hyphens.
    name = args.skill_name or saved.get("name") or \
        re.sub(r"[^a-z0-9]+", "-", repo.split("/")[1].lower()).strip("-") + "-search"
    skill_dir = skill_dir or f"skills/{name}"

    gi = target / ".gitignore"
    generated = {
        f"{skill_dir}/SKILL.md": SKILL_MD.format(name=name, repo=repo, content_dir=content_dir,
                                                skill_dir=skill_dir, **(ISSUE_SKILL_TEXT if issues else dict.fromkeys(ISSUE_SKILL_TEXT, ""))),
        WORKFLOW_PATH: render_workflow(content_dir, skill_dir, smoke, issues),
    }
    # repo_search.json records what the installer wrote, so a rerun can tell its own output,
    # safe to replace, from a file someone edited.
    config = {"repo": repo, "content_dir": content_dir, "issues": issues, "smoke_queries": smoke, "name": name,
              "generated": {rel: sha256(text) for rel, text in generated.items()}}
    files = {
        f"{skill_dir}/{SCRIPT}": (HERE / SCRIPT).read_text(),
        f"{skill_dir}/{CONFIG}": json.dumps(config, indent=2) + "\n",
        **generated,
        ".gitignore": with_gitignore(gi.read_text() if gi.exists() else ""),
    }
    # The installer owns repo_search.py and repo_search.json; .gitignore is only appended to.
    always = {f"{skill_dir}/{SCRIPT}", f"{skill_dir}/{CONFIG}", ".gitignore"}
    last_written = saved.get("generated", {})

    changes, conflicts = [], []
    for rel, text in files.items():
        path = target / rel
        if not path.exists():
            changes.append((rel, text, "create"))
        elif path.read_text() == text:
            print(f"unchanged  {rel}")
        elif args.force or rel in always or last_written.get(rel) == sha256(path.read_text()):
            changes.append((rel, text, "update"))
        else:
            conflicts.append(rel)
    if conflicts:
        sys.exit("these files were changed after the installer wrote them; rerun with --force to overwrite:\n  "
                 + "\n  ".join(conflicts))

    for rel, text, verb in changes:
        print(f"{'would ' + verb if args.dry_run else verb + 'd':<10} {rel}")
        if not args.dry_run:
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            if rel.endswith(".py"):
                path.chmod(0o755)

    if changes and not args.dry_run:
        print(f"""
Next:
  1. Try it locally: uv run {target / skill_dir / SCRIPT} search "some query"
  2. Commit and push to main. The {TAG} workflow builds the index and publishes it
     on the {TAG} release of {repo}.
  3. Other machines search the published index with read access to {repo}
     (GH_TOKEN, GITHUB_TOKEN or a logged-in gh).""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
