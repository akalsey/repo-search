#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["fastembed==0.9.1", "numpy>=1.26"]
# ///
"""Search a repo's text files and, optionally, its GitHub issues. One tool, same results for every bot.

Usage (uv, which reads the dependency block above, or python3 with
`pip install fastembed==0.9.1 numpy`):
  repo_search.py search "query" ["another query" ...] [-k 5] [--mode hybrid|keyword|vector] [--chunks]
                        [--type page|issue]
  repo_search.py build --out repo-search-index.sqlite [--base PREVIOUS.sqlite] [--refresh-issue N ...]
  repo_search.py info

Which repo and folder it searches comes from repo_search.json next to this script
({"repo": "owner/name", "content_dir": "docs", "issues": true}); install_repo_search.py
writes it when installing on a repo. The file is required. With "issues" set, the index
also holds the repo's issues and their comments (not pull requests, not bot comments).

Search combines SQLite full-text search (BM25) with vector search over a small
local embedding model (bge-small-en-v1.5, run through ONNX by fastembed), and
merges the two rankings with reciprocal rank fusion. Output is JSON.

Where the index comes from:
  - The repo-search-index workflow builds it on every push to main (and, with issues on,
    on every issue or comment change) and uploads it as the
    asset repo-search-index.sqlite on the release tagged repo-search-index. The tool downloads it
    through the GitHub API with GH_TOKEN (or GITHUB_TOKEN, or a logged-in gh) and
    caches it in REPO_SEARCH_CACHE/indexes/<owner>__<name>/, with the model shared
    across repos in REPO_SEARCH_CACHE/models. The default REPO_SEARCH_CACHE is
    ~/.cache/repo-search; point several users on one machine at one directory to
    share downloads.
  - When run from a checkout, the tool works on a private copy of the index in
    .repo-search/ and re-indexes any content files that differ, so results match the
    working tree without changing the shared cache.
  - If the model can't be loaded, search falls back to keyword-only and says so
    in "warnings".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import shutil
import subprocess
import sys
import urllib.error
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

RELEASE_TAG = "repo-search-index"  # must match TAG in install_repo_search.py
ASSET = f"{RELEASE_TAG}.sqlite"
MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SCHEMA_VERSION = "2"
MAX_CHUNK_CHARS = 1500
RRF_K = 60
CANDIDATES = 50
RELEASE_CHECK_SECONDS = 300
# Incremental issue fetches ask for changes since the last fetch started, minus this margin for clock skew.
ISSUE_SINCE_MARGIN_SECONDS = 300
MODEL_RETRY_SECONDS = 3600

WORKFLOW = Path(".github") / "workflows" / f"{RELEASE_TAG}.yml"
# Files under content_dir with these extensions are indexed. Markdown gets frontmatter and
# heading-aware sections; the rest are split on blank lines.
MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdx"}
TEXT_EXTENSIONS = MARKDOWN_EXTENSIONS | {".txt", ".text", ".rst", ".adoc", ".asciidoc", ".org"}


def load_config() -> dict:
    path = Path(__file__).resolve().with_name("repo_search.json")
    if not path.is_file():
        print(json.dumps({"error": f"no repo_search.json next to {Path(__file__).name}; "
                                   "install with install_repo_search.py"}))
        sys.exit(2)
    return json.loads(path.read_text())


def find_checkout(content_dir: str) -> Path | None:
    """The checkout this script sits in, if any. A synced skill copy has none."""
    for d in Path(__file__).resolve().parents:
        if (d / content_dir).is_dir() and (d / WORKFLOW).is_file():
            return d
    return None


CONFIG = load_config()
REPO = CONFIG["repo"]
CHECKOUT = find_checkout(CONFIG["content_dir"])
ROOT = CHECKOUT or Path(__file__).resolve().parent
CONTENT_ROOT = ROOT / CONFIG["content_dir"]
API = os.environ.get("REPO_SEARCH_API", "https://api.github.com")
CACHE = Path(os.environ.get("REPO_SEARCH_CACHE") or Path.home() / ".cache" / "repo-search")
# The model is the same for every repo; each repo's published index is cached separately.
INDEX_CACHE = CACHE / "indexes" / REPO.replace("/", "__")
STOPWORDS = set(
    "a an and are as at be by do does for from has have how i in is it its of on or "
    "that the this to was what when where which who whom why will with".split()
)

_model = None
_model_error: str | None = None


# ---------- model ----------

def get_model(force: bool = False):
    """Load the embedding model once. Returns None (and records why) if it can't load."""
    global _model, _model_error
    if _model is None and _model_error is None:
        # A failed first download retries with sleeps (~40s). Don't repeat that on every search.
        marker = CACHE / "model-unavailable"
        if not force and marker.exists() and time.time() - marker.stat().st_mtime < MODEL_RETRY_SECONDS:
            _model_error = f"model download failed recently; retrying after {MODEL_RETRY_SECONDS // 60} min ({marker.read_text().strip()})"
            return None
        try:
            from fastembed import TextEmbedding

            _model = TextEmbedding(MODEL, cache_dir=str(CACHE / "models"))
            marker.unlink(missing_ok=True)
        except Exception as e:  # missing package, no network for first download, etc.
            _model_error = f"{type(e).__name__}: {e}"
            CACHE.mkdir(parents=True, exist_ok=True)
            marker.write_text(_model_error)
    return _model


def embed(texts: list[str]):
    import numpy as np

    model = get_model()
    if model is None:
        return None
    vecs = np.array(list(model.embed(texts)), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs


def fastembed_version() -> str:
    try:
        from importlib.metadata import version

        return version("fastembed")
    except Exception:
        return "unknown"


# ---------- chunking ----------

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n?", re.S)
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
WIKILINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def parse_list(fm: str, key: str) -> str:
    m = re.search(rf"^{key}:\s*\[(.*?)\]\s*$", fm, re.M)
    return ", ".join(x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()) if m else ""


def plain(text: str) -> str:
    """Text used for indexing: wikilinks reduced to their label."""
    return WIKILINK.sub(lambda m: m.group(2) or m.group(1), text)


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def pack(paragraphs: list[str]) -> list[str]:
    chunks, cur = [], ""
    for p in paragraphs:
        pieces = [p] if len(p) <= MAX_CHUNK_CHARS else p.split("\n")
        for piece in pieces:
            if cur and len(cur) + len(piece) + 2 > MAX_CHUNK_CHARS:
                chunks.append(cur)
                cur = ""
            cur = f"{cur}\n\n{piece}" if cur else piece
    if cur.strip():
        chunks.append(cur)
    return chunks


def chunk_page(rel: str, text: str) -> list[dict]:
    title = Path(rel).stem
    base = {"path": rel, "title": title, "aliases": "", "tags": "", "type": "page", "url": None, "state": None}
    if Path(rel).suffix.lower() not in MARKDOWN_EXTENSIONS:
        return numbered(base, [("", text)])
    fm_match = FRONTMATTER.match(text)
    fm = fm_match.group(1) if fm_match else ""
    body = text[fm_match.end():] if fm_match else text
    aliases, tags = parse_list(fm, "aliases"), parse_list(fm, "tags")

    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in body.splitlines():
        h = HEADING.match(line)
        if h:
            heading = h.group(2).strip()
            sections.append(("" if heading == title else heading, []))
        else:
            sections[-1][1].append(line)

    return numbered(base | {"aliases": aliases, "tags": tags},
                    [(heading, "\n".join(lines)) for heading, lines in sections])


def issue_key(number: int) -> str:
    return f"#{number}"


def chunk_issue(doc: dict) -> list[dict]:
    base = {"path": issue_key(doc["number"]), "title": doc["title"], "aliases": ", ".join(doc["labels"]),
            "tags": "", "type": "issue", "url": doc["url"], "state": doc["state"]}
    comments = sorted(doc["comments"].values(), key=lambda c: (c["created_at"], c["id"]))
    return numbered(base, [("", doc["body"])] + [(f"comment by @{c['user']}", c["body"]) for c in comments])


def numbered(base: dict, sections: list[tuple[str, str]]) -> list[dict]:
    """One chunk per packed piece of each (heading, text) section, all sharing base's fields."""
    chunks = [base | {"heading": heading, "body": piece}
              for heading, text in sections for piece in pack(paragraphs(text.replace("\r\n", "\n")))]
    if not chunks:  # a page with only a title, or an issue with no body
        chunks = [base | {"heading": "", "body": ""}]
    for i, c in enumerate(chunks):
        c["seq"] = i
    return chunks


def embed_text(c: dict) -> str:
    if c["type"] == "issue":
        head = f"Issue {c['path']}: {c['title']}" + (f" [{c['aliases']}]" if c["aliases"] else "")
        head += f" — {c['heading']}" if c["heading"] else ""
        return f"{head}\n{c['body']}"
    head = c["title"] + (f" — {c['heading']}" if c["heading"] else "")
    if c["aliases"]:
        head += f" (also: {c['aliases']})"
    return f"{head}\n{plain(c['body'])}"


# ---------- index ----------

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha256 TEXT);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY, path TEXT, seq INTEGER, title TEXT, heading TEXT,
  aliases TEXT, tags TEXT, body TEXT, vec BLOB, type TEXT, url TEXT, state TEXT);
-- Each issue as last fetched, so an incremental build can apply changed comments to it.
-- This, not files, records which issues are indexed; their chunks have path issue_key(number).
CREATE TABLE IF NOT EXISTS issues (number INTEGER PRIMARY KEY, data TEXT, sha256 TEXT);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
  title, heading, aliases, body, content='', tokenize='porter unicode61');
"""


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    # Schema 1 indexes predate these columns. Adding them keeps an old published index
    # searchable (keyword-only, see cmd_search) until the workflow publishes a new one.
    have = {row[1] for row in db.execute("PRAGMA table_info(chunks)")}
    for col in ("type", "url", "state"):
        if col not in have:
            db.execute(f"ALTER TABLE chunks ADD COLUMN {col} TEXT")
    if "type" not in have:
        db.execute("UPDATE chunks SET type = 'page'")
        db.commit()
    return db


def get_meta(db) -> dict:
    return dict(db.execute("SELECT key, value FROM meta"))


def compatible(meta: dict) -> bool:
    """Whether an index's vectors and tables can be used by this version of the tool."""
    return (meta.get("schema_version"), meta.get("model")) == (SCHEMA_VERSION, MODEL)


def set_meta(db, **kv):
    db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in kv.items()])


def content_files() -> dict[str, str]:
    out = {}
    for d, dirs, names in os.walk(CONTENT_ROOT):
        dirs[:] = [x for x in dirs if not x.startswith(".")]  # skip .git, .obsidian and the like
        for name in names:
            p = Path(d) / name
            if p.suffix.lower() in TEXT_EXTENSIONS:
                out[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def delete_path(db, path: str):
    for cid, title, heading, aliases, body in db.execute(
        "SELECT id, title, heading, aliases, body FROM chunks WHERE path = ?", (path,)
    ).fetchall():
        # contentless FTS5 tables need the original values to delete a row
        db.execute("INSERT INTO fts(fts, rowid, title, heading, aliases, body) VALUES('delete', ?, ?, ?, ?, ?)",
                   (cid, title, heading, aliases, plain(body)))
    db.execute("DELETE FROM chunks WHERE path = ?", (path,))
    db.execute("DELETE FROM files WHERE path = ?", (path,))


def index_paths(db, paths: dict[str, str], warnings: list[str]):
    """(Re)index the given content files, {path: sha256}."""
    chunks = [c for path in sorted(paths) for c in chunk_page(path, (ROOT / path).read_text(encoding="utf-8", errors="replace"))]
    index_chunks(db, list(paths), chunks, warnings)
    db.executemany("INSERT OR REPLACE INTO files VALUES (?, ?)", sorted(paths.items()))


def index_chunks(db, keys: list[str], chunks: list[dict], warnings: list[str]):
    """Replace every chunk under the given paths with chunks. Embeds if the model is available."""
    for key in sorted(keys):
        delete_path(db, key)
    vecs = embed([embed_text(c) for c in chunks]) if chunks else None
    if chunks and vecs is None:
        warnings.append(f"model unavailable, {len(chunks)} chunk(s) indexed for keyword search only ({_model_error})")
    for i, c in enumerate(chunks):
        vec = vecs[i].tobytes() if vecs is not None else None
        cur = db.execute(
            "INSERT INTO chunks (path, seq, title, heading, aliases, tags, body, vec, type, url, state) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (c["path"], c["seq"], c["title"], c["heading"], c["aliases"], c["tags"], c["body"], vec,
             c["type"], c["url"], c["state"]))
        db.execute("INSERT INTO fts(rowid, title, heading, aliases, body) VALUES (?,?,?,?,?)",
                   (cur.lastrowid, c["title"], c["heading"], c["aliases"], plain(c["body"])))


def sync(db, warnings: list[str]) -> list[str]:
    """Bring the index in line with the local content working tree. Returns changed paths."""
    want = content_files()
    have = dict(db.execute("SELECT path, sha256 FROM files"))
    changed = {p: h for p, h in want.items() if have.get(p) != h}
    removed = sorted(set(have) - set(want))
    for p in removed:
        delete_path(db, p)
    if changed:
        index_paths(db, changed, warnings)
    if changed or removed:
        db.commit()
    return sorted(changed) + removed


# ---------- issues ----------

def github_json(url: str, token: str | None):
    with github_get(url, token, "application/vnd.github+json") as r:
        return json.load(r)


def github_pages(path: str, token: str | None, **params):
    """Every item of a paginated GitHub API list."""
    from urllib.parse import urlencode

    url = f"{API}{path}?{urlencode(params | {'per_page': 100})}"
    while url:
        with github_get(url, token, "application/vnd.github+json") as r:
            yield from json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        url = m.group(1) if m else None


def issue_doc(i: dict, comments: dict) -> dict:
    return {"number": i["number"], "title": i["title"], "body": i.get("body") or "", "state": i["state"],
            "labels": sorted(label["name"] for label in i.get("labels", [])), "url": i["html_url"],
            "comments": comments}


def set_comment(doc: dict, c: dict):
    if c["user"]["type"] != "Bot":
        doc["comments"][str(c["id"])] = {"id": c["id"], "user": c["user"]["login"], "body": c.get("body") or "",
                                          "created_at": c["created_at"]}


def fetch_issue(n: int, token: str | None) -> dict | None:
    """One issue with all its comments, or None if it's gone, a pull request, or moved to another repo."""
    try:
        i = github_json(f"{API}/repos/{REPO}/issues/{n}", token)
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return None
        raise
    # A transferred issue redirects to its new repo, where it has a new number. (A renamed repo
    # also redirects, but the number stays, so the repo URL can't be what decides this.)
    if "pull_request" in i or i["number"] != n:
        return None
    doc = issue_doc(i, {})
    for c in github_pages(f"/repos/{REPO}/issues/{n}/comments", token):
        set_comment(doc, c)
    return doc


def sync_issues(db, refresh: list[int], warnings: list[str]) -> int:
    """Bring the index's issues up to date with GitHub. Returns how many changed; raises if GitHub can't be read.

    The first sync lists every issue and comment. Later ones list only what changed since the
    last sync started. Those listings don't report deletions or transfers, so the workflow
    passes those issues as refresh, which refetches each one whole.

    Issues are listed newest first: an issue updated during the listing moves to the front,
    which can repeat an item on the next page but never skips one.
    """
    token = github_token()
    started = time.time()
    since = get_meta(db).get("issues_synced_at")
    params = {"since": since} if since else {}

    def stored(n: int) -> dict | None:
        row = db.execute("SELECT data FROM issues WHERE number = ?", (n,)).fetchone()
        return json.loads(row[0]) if row else None

    refresh = list(refresh)
    docs: dict[int, dict | None] = {}
    for i in github_pages(f"/repos/{REPO}/issues", token, state="all", sort="updated", direction="desc", **params):
        if "pull_request" in i:
            continue
        old = stored(i["number"])
        if old is None and since and i.get("comments"):
            # New to the index but already commented, e.g. transferred in: its older comments
            # predate since, so the comment listing below won't return them.
            refresh.append(i["number"])
        docs[i["number"]] = issue_doc(i, (old or {}).get("comments", {}))
    for c in github_pages(f"/repos/{REPO}/issues/comments", token, **params):
        n = int(c["issue_url"].rsplit("/", 1)[1])
        doc = docs.get(n) or stored(n)
        if doc is None:  # a pull request's comment
            continue
        set_comment(doc, c)
        docs[n] = doc
    for n in refresh:
        docs[n] = fetch_issue(n, token)

    changed = []
    for n, doc in sorted(docs.items()):
        if doc is None:
            db.execute("DELETE FROM issues WHERE number = ?", (n,))
            changed.append(n)
            continue
        data = json.dumps(doc, sort_keys=True)
        sha = hashlib.sha256(data.encode()).hexdigest()
        # Listings overlap by the clock-skew margin and include changes that aren't indexed (reactions,
        # assignees), so many listed issues are unchanged.
        if db.execute("SELECT 1 FROM issues WHERE number = ? AND sha256 = ?", (n, sha)).fetchone():
            continue
        db.execute("INSERT OR REPLACE INTO issues VALUES (?, ?, ?)", (n, data, sha))
        changed.append(n)
    index_chunks(db, [issue_key(n) for n in changed],
                 [c for n in changed if docs[n] is not None for c in chunk_issue(docs[n])], warnings)
    synced_at = datetime.fromtimestamp(started - ISSUE_SINCE_MARGIN_SECONDS, timezone.utc)
    set_meta(db, issues_synced_at=synced_at.strftime("%Y-%m-%dT%H:%M:%SZ"))
    db.commit()
    return len(changed)


def drop_issues(db):
    for (n,) in db.execute("SELECT number FROM issues").fetchall():
        delete_path(db, issue_key(n))
    db.execute("DELETE FROM issues")
    db.execute("DELETE FROM meta WHERE key = 'issues_synced_at'")
    db.commit()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def cmd_build(args) -> int:
    out = Path(args.out)
    if not CONTENT_ROOT.is_dir():
        print(f"no content directory at {CONTENT_ROOT}", file=sys.stderr)
        return 2
    if get_model(force=True) is None and not args.keyword_only:
        print(f"cannot load embedding model: {_model_error}\n(use --keyword-only to build without vectors)",
              file=sys.stderr)
        return 2
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    warnings: list[str] = []
    # Starting from the previous index means only changed pages and issues get embedded again.
    base = Path(args.base) if args.base else None
    if base and base.exists():
        with sqlite3.connect(base) as b:
            meta = get_meta(b)
        if compatible(meta):
            shutil.copyfile(base, tmp)
        else:
            warnings.append(f"{base} has another schema or model; building from scratch")
    db = connect(tmp)
    sync(db, warnings)
    if CONFIG.get("issues"):
        try:
            sync_issues(db, args.refresh_issue or [], warnings)
        except Exception as e:
            db.close()
            tmp.unlink(missing_ok=True)
            print(f"could not read issues from {REPO}: {e}", file=sys.stderr)
            return 2
    else:
        drop_issues(db)
    set_meta(db, schema_version=SCHEMA_VERSION, model=MODEL, dim=DIM,
             fastembed_version=fastembed_version(), commit=args.commit or git_commit(),
             built_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    db.commit()
    counts = index_counts(db)
    db.execute("VACUUM")
    db.close()
    os.replace(tmp, out)
    print(json.dumps({"built": str(out), **counts, "warnings": warnings}))
    return 0


# ---------- fetching the published index ----------

def github_token() -> str | None:
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok
    try:  # fall back to a logged-in gh, if there is one
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def github_get(url: str, token: str | None, accept: str):
    import urllib.request

    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "repo_search"})
    if token:
        # unredirected: the asset download redirects to storage that rejects GitHub auth
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=120)


def fetch_release(dest: Path, warnings: list[str]) -> bool:
    """Download the published index if it's newer than our cached copy. Returns True if dest is usable."""
    stamp = INDEX_CACHE / "release-check.json"
    try:
        last = json.loads(stamp.read_text())
    except Exception:
        last = {}
    if dest.exists() and time.time() - last.get("checked", 0) < RELEASE_CHECK_SECONDS:
        return True
    try:
        token = github_token()
        release = github_json(f"{API}/repos/{REPO}/releases/tags/{RELEASE_TAG}", token)
        asset = next((a for a in release.get("assets", []) if a["name"] == ASSET), None)
        if asset is None:
            raise RuntimeError("no published index asset")
        if not dest.exists() or last.get("asset_updated_at") != asset["updated_at"]:
            fd, tmp = tempfile.mkstemp(dir=INDEX_CACHE, suffix=".download")
            try:
                with os.fdopen(fd, "wb") as f, github_get(asset["url"], token, "application/octet-stream") as r:
                    while block := r.read(1 << 20):
                        f.write(block)
                os.replace(tmp, dest)  # atomic, so other bots reading the shared cache never see half a file
            finally:
                Path(tmp).unlink(missing_ok=True)
            last["asset_updated_at"] = asset["updated_at"]
        last["checked"] = time.time()
        stamp.write_text(json.dumps(last))
        return True
    except Exception as e:
        hint = "" if github_token() else "; set GH_TOKEN"
        if dest.exists():
            warnings.append(f"could not check for a newer published index, using cached copy ({e}{hint})")
            return True
        warnings.append(f"could not download published index ({e}{hint})")
        return False


def local_copy(shared: Path) -> Path:
    """A checkout gets its own copy of the index, so its uncommitted edits never reach the shared cache."""
    local = ROOT / ".repo-search" / ASSET
    local.parent.mkdir(exist_ok=True)
    if shared.exists():
        src = str(shared.stat().st_mtime_ns)
        current = None
        if local.exists():
            with sqlite3.connect(local) as db:
                current = get_meta(db).get("copied_from_mtime")
        if current != src:
            shutil.copyfile(shared, local)
            with sqlite3.connect(local) as db:
                db.execute("INSERT OR REPLACE INTO meta VALUES ('copied_from_mtime', ?)", (src,))
    return local


# ---------- search ----------

def fts_query(q: str) -> str | None:
    terms = sorted({t for t in re.findall(r"\w+", q.lower()) if t not in STOPWORDS})
    return " OR ".join(f'"{t}"' for t in terms) or None


def keyword_ranks(db, q: str, kind: str | None) -> list[int]:
    match = fts_query(q)
    if not match:
        return []
    rows = db.execute(
        "SELECT fts.rowid FROM fts JOIN chunks ON chunks.id = fts.rowid "
        "WHERE fts MATCH ? AND (? IS NULL OR chunks.type = ?) "
        "ORDER BY bm25(fts, 5.0, 2.0, 5.0, 1.0), fts.rowid LIMIT ?", (match, kind, kind, CANDIDATES)).fetchall()
    return [r[0] for r in rows]


def vector_ranks(db, q: str, matrix) -> list[int] | None:
    if matrix is None:
        return None
    ids, mat = matrix
    qv = embed([QUERY_PREFIX + q])
    if qv is None:
        return None
    scores = mat @ qv[0]
    order = sorted(range(len(ids)), key=lambda i: (-round(float(scores[i]), 6), ids[i]))
    return [ids[i] for i in order[:CANDIDATES]]


def load_matrix(db, kind: str | None):
    import numpy as np

    rows = db.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL AND (? IS NULL OR type = ?) ORDER BY id",
                      (kind, kind)).fetchall()
    if not rows:
        return None
    return [r[0] for r in rows], np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])


def snippet(body: str, n: int = 300) -> str:
    s = re.sub(r"\s+", " ", body).strip()
    return s if len(s) <= n else s[: n - 1].rsplit(" ", 1)[0] + "…"


def run_query(db, q: str, mode: str, k: int, per_page: bool, matrix, kind: str | None) -> dict:
    kw = keyword_ranks(db, q, kind) if mode in ("hybrid", "keyword") else []
    vec = vector_ranks(db, q, matrix) if mode in ("hybrid", "vector") else []
    used = mode
    if vec is None:
        vec = []
        used = "keyword"
    fused: dict[int, float] = {}
    for ranks in (kw, vec):
        for r, cid in enumerate(ranks):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
    kw_pos = {cid: r + 1 for r, cid in enumerate(kw)}
    vec_pos = {cid: r + 1 for r, cid in enumerate(vec)}

    rows = {}
    if fused:
        marks = ",".join("?" * len(fused))
        for row in db.execute(f"SELECT id, path, seq, title, heading, body, type, url, state FROM chunks "
                              f"WHERE id IN ({marks})",
                              list(fused)):
            rows[row[0]] = row
    ordered = sorted(fused, key=lambda c: (-round(fused[c], 6), rows[c][1], rows[c][2]))

    results, seen = [], set()
    for cid in ordered:
        _, path, seq, title, heading, body, kind_, url, state = rows[cid]
        if per_page and path in seen:
            continue
        seen.add(path)
        result = {"rank": len(results) + 1, "type": kind_, "path": path, "title": title, "heading": heading}
        result |= {k: v for k, v in (("url", url), ("state", state)) if v is not None}
        results.append(result | {"score": round(fused[cid], 6), "keyword_rank": kw_pos.get(cid),
                                 "vector_rank": vec_pos.get(cid), "snippet": snippet(body)})
        if len(results) == k:
            break
    return {"query": q, "mode": used, "results": results}


def cmd_search(args) -> int:
    warnings: list[str] = []
    INDEX_CACHE.mkdir(parents=True, exist_ok=True)
    in_checkout = CHECKOUT is not None and not args.no_sync

    if args.index:
        path = Path(args.index)
        if not path.exists():
            print(json.dumps({"error": f"no index at {path}"}))
            return 2
    else:
        path = INDEX_CACHE / ASSET
        have = path.exists() if args.offline else fetch_release(path, warnings)
        if not have and not in_checkout:
            print(json.dumps({"error": "no index available", "warnings": warnings}))
            return 2
        if in_checkout:
            path = local_copy(path)

    db = connect(path)
    meta = get_meta(db)
    if meta and not compatible(meta):
        if in_checkout:
            warnings.append(f"index built with {meta.get('model')}/schema {meta.get('schema_version')}; rebuilding locally")
            db.close()
            path.unlink()
            db = connect(path)
            # Keep local_copy from copying the same incompatible index over the rebuild next time.
            if "copied_from_mtime" in meta:
                set_meta(db, copied_from_mtime=meta["copied_from_mtime"])
            meta = {}
        else:
            warnings.append(f"index built with a different model or schema ({meta.get('model')}); keyword search only")
            args.mode = "keyword"
    if not meta:
        set_meta(db, schema_version=SCHEMA_VERSION, model=MODEL, dim=DIM,
                 fastembed_version=fastembed_version(), commit="local", built_at="local")
    synced = sync(db, warnings) if in_checkout else []
    if synced:
        warnings.append(f"re-indexed {len(synced)} local file(s) that differ from the published index")

    matrix = load_matrix(db, args.type) if args.mode in ("hybrid", "vector") else None
    if args.mode in ("hybrid", "vector") and get_model() is None:
        warnings.append(f"embedding model unavailable, keyword search only ({_model_error})")
        matrix = None
    if matrix is not None:
        total = db.execute("SELECT count(*) FROM chunks WHERE ? IS NULL OR type = ?", (args.type, args.type)).fetchone()[0]
        if len(matrix[0]) < total:
            warnings.append(f"{total - len(matrix[0])} chunk(s) have no vector and only match by keyword")

    out = {
        "index": {k: get_meta(db).get(k) for k in ("commit", "built_at", "model")},
        "warnings": sorted(set(warnings)),
        "searches": [run_query(db, q, args.mode, args.k, not args.chunks, matrix, args.type) for q in args.query],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def index_counts(db) -> dict:
    return {"files": db.execute("SELECT count(*) FROM files").fetchone()[0],
            "issues": db.execute("SELECT count(*) FROM issues").fetchone()[0],
            "chunks": db.execute("SELECT count(*) FROM chunks").fetchone()[0]}


def cmd_info(args) -> int:
    path = Path(args.index) if args.index else INDEX_CACHE / ASSET
    if not path.exists():
        print(json.dumps({"error": f"no index at {path}"}))
        return 2
    db = connect(path)
    info = get_meta(db) | index_counts(db)
    info["path"] = str(path)
    print(json.dumps(info, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=f"Search the {REPO} text files"
                                             + (" and issues." if CONFIG.get("issues") else "."))
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="search the index; prints JSON")
    s.add_argument("query", nargs="+", help="one or more queries (the model loads once for all of them)")
    s.add_argument("-k", type=int, default=5, help="results per query (default 5)")
    s.add_argument("--mode", choices=["hybrid", "keyword", "vector"], default="hybrid")
    s.add_argument("--chunks", action="store_true", help="return every matching chunk, not just the best per page")
    s.add_argument("--type", choices=["page", "issue"], help="only return pages or only issues")
    s.add_argument("--index", help="use this index file instead of the published one")
    s.add_argument("--offline", action="store_true", help="don't check GitHub for a newer published index")
    s.add_argument("--no-sync", action="store_true", help="don't re-index local content changes")
    s.set_defaults(func=cmd_search)

    b = sub.add_parser("build", help=f"build the index from {CONFIG['content_dir']}/"
                                     + (" and the repo's issues" if CONFIG.get("issues") else ""))
    b.add_argument("--out", default=ASSET)
    b.add_argument("--base", help="previous index to update rather than starting from scratch (ignored if missing)")
    b.add_argument("--refresh-issue", type=int, action="append", metavar="N",
                   help="refetch this issue whole, dropping it if deleted or transferred (repeatable)")
    b.add_argument("--commit", help="commit SHA to record (default: git HEAD)")
    b.add_argument("--keyword-only", action="store_true", help="build without vectors if the model can't load")
    b.set_defaults(func=cmd_build)

    i = sub.add_parser("info", help="show what the cached (or given) index was built from")
    i.add_argument("--index")
    i.set_defaults(func=cmd_info)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
