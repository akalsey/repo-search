"""Tests for indexing the repo's GitHub issues, against a fake GitHub API.

Run: uv run --with pytest --with numpy pytest tests/
"""
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from conftest import INSTALLED, install, run_script

REPO = "someone/notes-repo"
API_REPO = f"/repos/{REPO}"
PAGE_SIZE = 2  # small, so the tests exercise pagination


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeGitHub:
    def __init__(self):
        self.issues: dict[int, dict] = {}
        self.comments: list[dict] = []
        self.requests: list[str] = []
        self._next_comment = 1000

    def issue(self, number, title, body, state="open", labels=(), pr=False, updated="2020-01-01T00:00:00Z"):
        self.issues[number] = {
            "number": number, "title": title, "body": body, "state": state,
            "labels": [{"name": n} for n in labels], "user": {"login": "alice", "type": "User"},
            "html_url": f"https://github.com/{REPO}/issues/{number}",
            "repository_url": f"https://api.github.com/repos/{REPO}", "updated_at": updated,
            **({"pull_request": {"url": "x"}} if pr else {}),
        }

    def comment(self, number, body, login="bob", bot=False, updated="2020-01-01T00:00:00Z"):
        self._next_comment += 1
        self.comments.append({
            "id": self._next_comment, "issue_url": f"https://api.github.com/repos/{REPO}/issues/{number}",
            "body": body, "user": {"login": login, "type": "Bot" if bot else "User"},
            "created_at": updated, "updated_at": updated,
        })


def paginate(handler, items, query):
    page = int(query.get("page", ["1"])[0])
    chunk = items[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
    link = None
    if page * PAGE_SIZE < len(items):
        q = {k: v[0] for k, v in query.items()} | {"page": str(page + 1)}
        link = f'<{handler.base}{urlparse(handler.path).path}?{"&".join(f"{k}={v}" for k, v in q.items())}>; rel="next"'
    return chunk, link


@pytest.fixture
def github():
    gh = FakeGitHub()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.base = f"http://127.0.0.1:{self.server.server_port}"
            url = urlparse(self.path)
            query = parse_qs(url.query)
            gh.requests.append(self.path)
            since = query.get("since", [""])[0]
            body, link, status = None, None, 200
            for i in gh.issues.values():  # the API reports each issue's comment count
                i["comments"] = sum(c["issue_url"].endswith(f"/issues/{i['number']}") for c in gh.comments)
            parts = url.path[len(API_REPO):].strip("/").split("/")
            if parts == ["issues"]:
                items = sorted((i for i in gh.issues.values() if i["updated_at"] >= since),
                               key=lambda i: (i["updated_at"], i["number"]))
                body, link = paginate(self, items, query)
            elif parts == ["issues", "comments"]:
                items = [c for c in gh.comments if c["updated_at"] >= since]
                body, link = paginate(self, items, query)
            elif len(parts) == 2 and parts[0] == "issues" and parts[1].isdigit():
                body = gh.issues.get(int(parts[1]))
                status = 200 if body else 404
            elif len(parts) == 3 and parts[0] == "issues" and parts[2] == "comments":
                items = [c for c in gh.comments if c["issue_url"].endswith(f"/issues/{parts[1]}")]
                body, link = paginate(self, items, query)
            else:
                status = 404
            data = json.dumps(body if status == 200 else {"message": "Not Found"}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if link:
                self.send_header("Link", link)
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    # A short poll interval keeps shutdown from waiting half a second per test.
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    gh.api = f"http://127.0.0.1:{server.server_port}"
    yield gh
    server.shutdown()


@pytest.fixture
def installed(target):
    install(target, "--issues")
    return target / INSTALLED


def run(script, github, tmp_path, *args):
    return run_script(script, tmp_path / "cache", *args, REPO_SEARCH_API=github.api)


def build(script, github, tmp_path, out, *args):
    r = run(script, github, tmp_path, "build", "--keyword-only", "--out", out, *args)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


def search(script, github, tmp_path, index, *args):
    r = run(script, github, tmp_path, "search", "--mode", "keyword", "--index", index, *args)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


def results(out, i=0):
    return out["searches"][i]["results"]


@pytest.fixture
def seeded(github):
    github.issue(7, "Login crashes on Safari", "The login page throws a TypeError.", labels=["bug"])
    github.issue(8, "Add dark mode", "Users want a dark theme.", state="closed")
    github.issue(9, "Refactor login handler", "PR body about login.", pr=True)
    github.comment(7, "Reproduced with the zebra keyboard plugin enabled.")
    github.comment(7, "Automated triage: zebra label applied", login="triage-bot", bot=True)
    github.comment(9, "PR comment mentioning zebra")
    return github


def test_build_indexes_issues_and_their_comments(installed, seeded, tmp_path):
    idx = tmp_path / "idx.sqlite"
    build(installed, seeded, tmp_path, idx)
    hit = results(search(installed, seeded, tmp_path, idx, "safari login crash"))[0]
    assert hit["type"] == "issue" and hit["path"] == "#7" and hit["state"] == "open"
    assert hit["url"] == f"https://github.com/{REPO}/issues/7"
    zebra = results(search(installed, seeded, tmp_path, idx, "--chunks", "zebra"))
    # the human comment on issue 7 is found; the bot comment and the PR comment are not
    assert [r["path"] for r in zebra] == ["#7"]
    assert "Reproduced" in zebra[0]["snippet"]


def test_pull_requests_are_not_indexed(installed, seeded, tmp_path):
    idx = tmp_path / "idx.sqlite"
    build(installed, seeded, tmp_path, idx)
    paths = {r["path"] for r in results(search(installed, seeded, tmp_path, idx, "-k", "20", "login"))}
    assert "#9" not in paths and "#7" in paths


def test_type_filter(installed, seeded, tmp_path):
    idx = tmp_path / "idx.sqlite"
    seeded.issue(10, "Widget pricing is wrong", "The widget price shows twelve dollars.")
    build(installed, seeded, tmp_path, idx)
    both = {r["type"] for r in results(search(installed, seeded, tmp_path, idx, "widget"))}
    assert both == {"page", "issue"}
    pages = results(search(installed, seeded, tmp_path, idx, "--type", "page", "widget"))
    assert pages and {r["type"] for r in pages} == {"page"}
    issues = results(search(installed, seeded, tmp_path, idx, "--type", "issue", "widget"))
    assert issues and {r["type"] for r in issues} == {"issue"}


def test_incremental_build_fetches_only_changes(installed, seeded, tmp_path):
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    seeded.requests.clear()
    seeded.issues[8].update(title="Add dark mode and a quokka theme", updated_at=now())
    seeded.comment(7, "Also happens with the platypus extension", updated=now())
    build(installed, seeded, tmp_path, second, "--base", first)
    assert all("since=" in r for r in seeded.requests), seeded.requests
    assert results(search(installed, seeded, tmp_path, second, "quokka"))[0]["path"] == "#8"
    assert results(search(installed, seeded, tmp_path, second, "platypus"))[0]["path"] == "#7"
    # older comments on the changed issue survive the incremental update
    assert results(search(installed, seeded, tmp_path, second, "zebra"))[0]["path"] == "#7"


def test_refresh_issue_drops_a_deleted_issue(installed, seeded, tmp_path):
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    del seeded.issues[7]
    build(installed, seeded, tmp_path, second, "--base", first, "--refresh-issue", "7")
    assert not results(search(installed, seeded, tmp_path, second, "safari"))


def test_refresh_issue_drops_a_deleted_comment(installed, seeded, tmp_path):
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    seeded.comments = [c for c in seeded.comments if "zebra keyboard" not in c["body"]]
    build(installed, seeded, tmp_path, second, "--base", first, "--refresh-issue", "7")
    assert not results(search(installed, seeded, tmp_path, second, "keyboard"))
    assert results(search(installed, seeded, tmp_path, second, "safari"))[0]["path"] == "#7"


def test_full_build_without_base_drops_issues_that_are_gone(installed, seeded, tmp_path):
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    del seeded.issues[8]
    build(installed, seeded, tmp_path, second)
    assert not results(search(installed, seeded, tmp_path, second, "dark mode"))


def test_local_sync_keeps_published_issues(installed, seeded, tmp_path):
    """Searching from a checkout re-indexes local pages but must not drop the issue rows."""
    idx = tmp_path / "idx.sqlite"
    build(installed, seeded, tmp_path, idx)
    (installed.parents[2] / "docs" / "New Page.md").write_text("# New Page\n\nsafari notes\n")
    paths = {x["path"] for x in results(search(installed, seeded, tmp_path, idx, "safari"))}
    assert {"#7", "docs/New Page.md"} <= paths


def test_issue_fetch_failure_fails_the_build(installed, tmp_path):
    r = run_script(installed, tmp_path / "cache", "build", "--keyword-only", "--out", tmp_path / "x.sqlite",
                   REPO_SEARCH_API="http://127.0.0.1:9")
    assert r.returncode != 0 and not (tmp_path / "x.sqlite").exists()


def test_issues_off_by_default(target, seeded, tmp_path):
    install(target)
    script = target / INSTALLED
    idx = tmp_path / "idx.sqlite"
    build(script, seeded, tmp_path, idx)
    assert not seeded.requests
    assert {x["type"] for x in results(search(script, seeded, tmp_path, idx, "widget"))} == {"page"}


def test_issue_arriving_with_old_comments_gets_them(installed, seeded, tmp_path):
    """A transferred-in issue brings comments older than the incremental listing's since."""
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    seeded.issue(40, "Moved here from elsewhere", "Body.", updated=now())
    seeded.comment(40, "An old comment about the wombat")
    build(installed, seeded, tmp_path, second, "--base", first)
    assert results(search(installed, seeded, tmp_path, second, "wombat"))[0]["path"] == "#40"


def test_refresh_keeps_an_issue_after_a_repo_rename(installed, seeded, tmp_path):
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    seeded.issues[7]["repository_url"] = "https://api.github.com/repos/someone/renamed-repo"
    build(installed, seeded, tmp_path, second, "--base", first, "--refresh-issue", "7")
    assert results(search(installed, seeded, tmp_path, second, "safari"))[0]["path"] == "#7"


def test_refresh_drops_a_transferred_issue(installed, seeded, tmp_path):
    """The API redirects a transferred issue to its new repo, where it has a new number."""
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    build(installed, seeded, tmp_path, first)
    moved = seeded.issues.pop(7) | {"number": 3, "repository_url": "https://api.github.com/repos/someone/other"}
    seeded.issues[7] = moved  # served at the old URL, as the redirect would
    build(installed, seeded, tmp_path, second, "--base", first, "--refresh-issue", "7")
    assert not results(search(installed, seeded, tmp_path, second, "safari"))
