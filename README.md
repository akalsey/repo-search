# repo-search

repo-search searches a GitHub repo's folder of markdown and other text files, and optionally the repo's issues, by keyword and by meaning. It runs on whatever machine needs it. It has no server, no hosted vector database and no API keys. A GitHub Actions workflow builds the search index when files or issues change and publishes it as a release asset. Each machine downloads that file and searches it locally with a small embedding model, then prints JSON.

It was first built inside akalsey/bot-backoffice, so that a group of AI agents sharing one knowledge base would get the same answer to the same question. This README is the spec for the standalone version: what it does, why it's built this way, and how each part works.

## Quick start

```
./install_repo_search.py ~/projects/my-notes --content-dir docs
cd ~/projects/my-notes
uv run skills/my-notes-search/repo_search.py search "how do we deploy"
```

Then commit and push the new files. On the next push to main, the workflow publishes the index, and any machine with read access to the repo can search it.

## Contents

- `repo_search.py`: the search tool. One file with three subcommands: `search`, `build` and `info`.
- `install_repo_search.py`: the installer. It copies `repo_search.py` into a repo, with that repo's configuration, agent instructions and workflow.
- `tests/`: tests for both.

## Design goals

1. **Every caller gets the same results.** Every caller searches the same published index with the same model and the same ranking code. Ties break on fixed keys, so ranking doesn't depend on hash order or float noise. When two agents disagree about what the repo says, it is never because their search tools differ.
2. **No infrastructure to run.** The index is one SQLite file. GitHub Actions builds it and a GitHub release hosts it. There is no service to deploy, monitor or pay for, and no embedding API to call.
3. **Keep the index out of git history.** The index is a build artifact. It's published as a release asset and never committed, so the repo doesn't grow with each rebuild.
4. **Run anywhere Python runs.** The embedding model is small, about 70 MB, and runs on CPU through ONNX. Dependencies are declared inline, so `uv run repo_search.py` installs them itself.
5. **Degrade, don't fail.** Without the model, search falls back to keyword-only. Without network or GitHub access, it uses the last index it downloaded. Every fallback is reported in a `warnings` field, so the caller knows what it got.
6. **Output is for programs.** Output is JSON with stable fields: path, heading, score, the rank from each method, and a snippet. The index metadata names the commit the index was built from, so a caller can tell how fresh it is.
7. **Load the model once per call.** Loading the model costs more than querying it, so `search` takes any number of queries in one call.
8. **A writer's own edits show up at once.** Run from a checkout, the tool also indexes local changes that haven't been pushed, in a private copy of the index. Those changes never reach the shared copy other callers read.
9. **Share downloads on one machine.** Several agents on one machine share one cache directory: one model download, and one index download per repo.
10. **Read-only to GitHub.** The search tool reads releases and never writes. Only the CI workflow publishes.

### Non-goals

- Very large corpora. Vector search compares the query against every chunk in memory. That stays fast up to tens of thousands of chunks.
- Binary documents such as PDF or Word, source code, pull requests, and hosts other than GitHub.
- Live updates. The published index is only as fresh as the last workflow run, usually within minutes of a push.
- Access control within a repo. Anyone who can read the repo's releases can read the whole index.

## How it works

```
 push to main ──▶ repo-search-index ──▶ build index ──▶ smoke test ──▶ upload repo-search-index.sqlite
 (or issue event) workflow (Actions)    (model+FTS)                    to the repo-search-index release
                                                                                │
                                                                                ▼
 caller ──▶ repo_search.py search ──▶ newer index published? ──▶ download to the shared cache
                    │                  (checked at most every 5 min)
                    ├─ inside a checkout: copy the index, re-index changed local files
                    ▼
            keyword ranking + vector ranking ──▶ reciprocal rank fusion ──▶ JSON
```

### Configuration

`repo_search.json` sits next to `repo_search.py`:

```json
{
  "repo": "owner/name",
  "content_dir": "docs",
  "issues": true,
  "smoke_queries": ["a query the CI smoke test must find results for"],
  "name": "name-search",
  "generated": {"path": "sha256 of what the installer wrote"}
}
```

`repo_search.py` reads only `repo`, `content_dir` and `issues`. The other keys belong to the installer. Keeping the configuration in a separate file means `repo_search.py` is byte-identical in every repo, so upgrading means replacing one file.

The file is required. Without it, `repo_search.py` prints an error and exits with code 2.

### Finding the checkout

The tool walks up from its own location looking for a directory that contains both `content_dir` and `.github/workflows/repo-search-index.yml`. If it finds one, it is running inside a checkout. A copy that lives outside any checkout, such as one in an AI agent's skill library, finds no such directory and only reads the published index.

### Chunking

Every file under `content_dir` with one of these extensions is indexed, except under folders whose names start with a dot, which aren't walked at all: `.md`, `.markdown`, `.mdx`, `.txt`, `.text`, `.rst`, `.adoc`, `.asciidoc`, `.org`. Bytes that aren't valid UTF-8 are replaced rather than failing the build.

Markdown files (`.md`, `.markdown`, `.mdx`) are chunked like this:

1. YAML frontmatter is stripped. `aliases: [..]` and `tags: [..]` are read, but only in the inline-list form.
2. The body is split into sections at `#` through `####` headings. A heading that repeats the page title (the file name without `.md`) is treated as no heading.
3. Each section's paragraphs are packed into chunks of at most 1,500 characters. A paragraph longer than that is split on line breaks.
4. A page with no body still gets one chunk, so its title can match.

Every other format is one section with no heading, split on blank lines and packed the same way. Heading syntax differs between formats, and a `#` line in a plain-text file is as likely to be a comment as a heading, so none of it is parsed.

Obsidian wikilinks (`[[Page]]`, `[[Page|label]]`) are reduced to their label text for indexing and embedding. The stored chunk body keeps the original markdown.

### Issues

With `"issues": true`, the index also holds the repo's issues. Pull requests and comments from bot accounts are left out.

Each issue is chunked like a page whose first section is the issue body and whose remaining sections are its comments, oldest first, each headed `comment by @user`. Its path is `#N`, its title is the issue title, and its labels fill the `aliases` column, so they carry title-level weight in keyword ranking.

The first build lists every issue and every comment through two paginated API endpoints (`/issues?state=all` and `/issues/comments`). The build records when that fetch started, minus five minutes for clock skew, as `issues_synced_at`. Later builds pass that as `since`, so they fetch and re-embed only what changed. Each fetched issue is stored whole in the `issues` table with a hash, so a changed comment can be merged into its issue without fetching the issue's other comments, and an issue whose indexed content hasn't changed (a reaction, a new assignee) isn't embedded again.

Those listings never report a deleted issue, a transferred issue or a deleted comment. `build --refresh-issue N` refetches issue N with all its comments, and drops it if it's gone, has become a pull request, or was transferred. A transferred issue redirects to its new repo under a new number; a renamed repo also redirects but keeps the number, so the number is what's checked. The workflow passes the issue this way on every deleted or transferred event (issue or comment), and a daily scheduled build starts from scratch to catch anything an incremental build missed.

An issue that is new to the index but already has comments, such as one transferred in, is also refetched whole, because its older comments predate `since`. Issues are listed newest first, so an issue updated while the listing is being paged moves onto a page already read: that can repeat an item, but never skips one.

If GitHub can't be read, the build fails rather than publishing an index with stale or missing issues.

### The index

The index is one SQLite file with these tables:

| Table | Contents |
|---|---|
| `meta` | `schema_version`, `model`, `dim`, `fastembed_version`, `commit`, `built_at`, and `issues_synced_at` when issues are on |
| `files` | path and SHA-256 of each indexed file, for incremental re-indexing |
| `chunks` | path, sequence, title, heading, aliases, tags, body, the vector (384 float32 values, normalized), and `type` (`page` or `issue`), plus `url` and `state` for issues |
| `issues` | each issue as last fetched, as JSON, with its SHA-256, so incremental builds can apply changed comments and skip unchanged issues |
| `fts` | an FTS5 table over title, heading, aliases and body, with the `porter unicode61` tokenizer |

The FTS table is *contentless* (`content=''`), so chunk text is stored once, in `chunks`. Deleting a row from it means passing the original values back to FTS5, which `delete_path` does.

The text that gets embedded is `Title — Heading (also: aliases)` followed by the chunk body. That gives each chunk the context of its page, so a section such as "Who" on a pricing page still embeds as being about pricing. An issue chunk embeds as `Issue #N: Title [labels] — comment by @user` followed by the chunk body.

### Search

Each query runs two rankings, each returning up to 50 candidates:

- **Keyword.** The query is lower-cased and split into words, stopwords are dropped, and the remaining terms are OR'd as an FTS5 match. Results are ordered by BM25 with column weights title 5, heading 2, aliases 5, body 1. Matches in a title or alias count for much more than matches in body text.
- **Vector.** The query is embedded with bge's retrieval prefix (`Represent this sentence for searching relevant passages: `) and scored by dot product against every chunk vector. The vectors are normalized, so the dot product is the cosine similarity.

The two lists are merged with reciprocal rank fusion: each chunk scores `Σ 1/(60 + rank)` across the lists it appears in. RRF needs no score normalization between BM25 and cosine, and it rewards chunks that both methods rank highly. Ties break on rounded score, then path, then chunk sequence, so results are deterministic.

By default the tool returns the best chunk per page, up to `-k` pages (default 5). `--chunks` returns every matching chunk. `--mode keyword` skips the model entirely, which is faster for exact names. `--mode vector` uses only the vector ranking. `--type page` or `--type issue` restricts both rankings to one kind before they are merged.

### Getting the published index

- The workflow uploads `repo-search-index.sqlite` to a release tagged `repo-search-index`. The release is created on first run and marked as a prerelease.
- `search` checks the release through the GitHub API at most every 5 minutes. It downloads again only when the asset's `updated_at` has changed.
- Downloads go to a temporary file and are moved into place atomically, so another process reading the shared cache never sees a partial file.
- Authentication uses `GH_TOKEN`, then `GITHUB_TOKEN`, then `gh auth token`. Public repos need none.
- The `Authorization` header is set as unredirected, because the asset download redirects to storage that rejects GitHub credentials.
- If the check fails and a cached index exists, the tool searches the cached index and adds a warning. If no index exists at all and it isn't in a checkout, it exits with an error.

### Cache layout

```
$REPO_SEARCH_CACHE/               default ~/.cache/repo-search; point several users at one directory to share downloads
  models/                         embedding model, shared across repos
  model-unavailable               marker set when a model load failed (see below)
  indexes/<owner>__<name>/
    repo-search-index.sqlite      the published index for that repo
    release-check.json            when it was last checked, and the asset's updated_at
```

When loading the model fails, for example because the first download had no network, the failure is recorded in the `model-unavailable` marker. Later calls skip the load for an hour rather than repeating fastembed's roughly 40 seconds of retries on every search. `build` ignores the marker.

### Working in a checkout

Inside a checkout, `search` copies the cached index to `<checkout>/.repo-search/repo-search-index.sqlite`, and copies it again whenever the cached index's modification time changes. It then compares each file's SHA-256 against the `files` table, re-indexes changed and new files, and drops deleted ones. Issue rows are left as published; a checkout never fetches issues itself. The results reflect the working tree, and the shared cache is never modified. If no published index exists yet, the copy starts empty and the whole folder is indexed locally.

If the published index was built with a different model or schema version, a checkout rebuilds its private copy from scratch. A copy outside a checkout falls back to keyword-only and warns, because vectors from a different model can't be compared with this model's query vectors.

### Building

`repo_search.py build --out FILE [--base PREVIOUS] [--refresh-issue N ...] [--commit SHA]` builds into a temporary file, records the metadata, runs VACUUM, and moves the file into place. With `--base`, it starts from a copy of that earlier index and re-embeds only files and issues that changed. A missing base, or one built with another schema or model, means a build from scratch. If issues are turned off, a base's issue rows are dropped. It refuses to run if the model can't load, because a published index without vectors would silently downgrade every caller to keyword search. `--keyword-only` overrides that refusal for testing.

### The workflow

`.github/workflows/repo-search-index.yml` is generated by the installer. It runs on pushes to main and on pull requests that touch the content folder, the script, its config or the workflow itself, and it can also be run by hand. With issues on, it also runs when an issue is opened, edited, closed, reopened, labeled, unlabeled, deleted or transferred, when an issue comment is created, edited or deleted, and daily on a schedule. Comments on pull requests are skipped. It:

1. Installs uv, with the dependency cache keyed on `repo_search.py`.
2. Restores the model from the Actions cache. The cache key is derived from `MODEL` and the fastembed version pin, so changing either one invalidates it.
3. Downloads the published index as the base for an incremental build, except on the scheduled run.
4. Builds the index. On a deleted or transferred event it passes `--refresh-issue` with that issue's number.
5. Smoke-tests it: it searches with `--offline --no-sync` and asserts there are no warnings and that every search ran in hybrid mode. If smoke queries are configured, it also asserts each one returned results.
6. Except on pull requests, creates the `repo-search-index` release if needed and uploads the index, replacing the previous one.

A push or pull request run cancels an earlier one for the same ref, so the newest commit wins. Other runs are never cancelled, because a run carrying `--refresh-issue` can't be repeated by a later one. GitHub still keeps only one pending run per concurrency group, so in a burst of issue events a queued refresh run can be replaced by a newer one, and a push can cancel a run in progress. A deletion lost that way stays searchable until the daily rebuild.

## Output

```json
{
  "index": {"commit": "c8f75fd…", "built_at": "2026-11-30T19:15:53Z", "model": "BAAI/bge-small-en-v1.5"},
  "warnings": [],
  "searches": [
    {"query": "how do we deploy", "mode": "hybrid", "results": [
      {"rank": 1, "type": "page", "path": "docs/Deploys.md", "title": "Deploys", "heading": "Production",
       "score": 0.032787, "keyword_rank": 1, "vector_rank": 1,
       "snippet": "We deploy containers to the docker host with systemd units…"},
      {"rank": 2, "type": "issue", "path": "#412", "title": "Deploy hangs on migrations",
       "heading": "comment by @dana", "url": "https://github.com/owner/name/issues/412", "state": "closed",
       "score": 0.031754, "keyword_rank": 3, "vector_rank": 2,
       "snippet": "The systemd unit times out while migrations run…"}
    ]}
  ]
}
```

| Field | Meaning |
|---|---|
| `index.commit` | Commit the index was built from. `local` for an index that only exists in a checkout. |
| `warnings` | Every fallback or degradation, deduplicated. Empty means a full hybrid search over a current index. |
| `searches[].mode` | The mode actually used. It's `keyword` when the model couldn't load, even if hybrid was requested. |
| `results[].type` | `page` for a file, `issue` for an issue. |
| `results[].path` | Path of the file relative to the repo root, or `#N` for an issue. |
| `results[].url`, `state` | Issues only: the issue's web URL, and `open` or `closed`. |
| `results[].heading` | Section the chunk came from. Empty for the top of the page or the issue body; `comment by @user` for an issue comment. |
| `results[].score` | RRF score. Only meaningful for comparing results within one query. |
| `results[].keyword_rank`, `vector_rank` | Position in each ranking, or `null` if the chunk wasn't in that list. |
| `results[].snippet` | First 300 characters of the chunk, whitespace collapsed. |

On a fatal error the tool prints `{"error": "...", ...}` and exits with code 2.

## Commands

```
repo_search.py search QUERY [QUERY ...] [-k N] [--mode hybrid|keyword|vector] [--chunks]
                        [--type page|issue] [--index FILE] [--offline] [--no-sync]
repo_search.py build [--out FILE] [--base FILE] [--refresh-issue N ...] [--commit SHA] [--keyword-only]
repo_search.py info [--index FILE]
```

| Flag | Effect |
|---|---|
| `--index FILE` | Search this file instead of the published index. |
| `--offline` | Don't check GitHub for a newer index. |
| `--no-sync` | Don't re-index local changes, even inside a checkout. |

`info` prints the index metadata plus file, issue and chunk counts.

The environment variable `REPO_SEARCH_CACHE` sets the cache directory. `REPO_SEARCH_API` replaces `https://api.github.com`; the tests use it to point at a fake API.

## The installer

```
install_repo_search.py TARGET [--content-dir DIR] [--issues | --no-issues] [--repo OWNER/NAME] [--skill-dir DIR]
                     [--skill-name NAME] [--smoke-query Q ...] [--force] [--dry-run]
```

`install_repo_search.py` and `repo_search.py` must sit in the same folder, because the installer installs the `repo_search.py` beside it. The installer itself uses only the standard library.

It writes these files into the target checkout and never commits or pushes:

| File | Contents |
|---|---|
| `<skill-dir>/repo_search.py` | Copy of the tool, made executable. |
| `<skill-dir>/repo_search.json` | The settings, plus SHA-256 hashes of the generated files. |
| `<skill-dir>/SKILL.md` | Agent instructions written for that repo. |
| `.github/workflows/repo-search-index.yml` | The workflow, rendered from a template. |
| `.gitignore` | Adds `repo-search-index.sqlite`, `.repo-search-cache/` and `.repo-search/`. Existing lines are left alone. |

Defaults:

- The repo comes from the `origin` remote. HTTPS, SSH and `ssh://` GitHub URLs are all recognized.
- The content folder defaults to `docs`, and must already exist.
- Issues are off. `--issues` turns them on: the workflow gains the issue triggers and `issues: read` permission, and SKILL.md describes issue results.
- The skill name is `<repo-name>-search`, lower-cased with anything other than letters and digits turned into hyphens. The skill directory is `skills/<skill-name>`.

### Reruns and upgrades

Rerunning the installer is how an installed repo upgrades.

- **Settings carry over.** The installer finds the earlier install from the script path in the existing workflow, then reads that install's `repo_search.json` for the repo, folder, issues setting, smoke queries and skill name. A plain `install_repo_search.py TARGET` reproduces the earlier install. Flags override the saved settings.
- **Its own files are always updated.** `repo_search.py` and `repo_search.json` are replaced, and `.gitignore` is only ever appended to.
- **Generated files are protected.** SKILL.md and the workflow are replaced when their current hash matches what the installer last wrote, meaning nobody has edited them. If someone has edited one, the installer exits before writing anything and names the file. `--force` overwrites it.
- **Unchanged files are reported as `unchanged`.** A rerun with nothing new to write changes nothing.
- **`--dry-run`** lists what would be created or updated without writing.

## Testing

```
uv run --with pytest --with numpy pytest tests/
```

The tests run in an environment without fastembed, so the tool falls back to keyword search and never downloads the model. `tests/test_repo_search_install.py` covers:

- installing into a scratch repo, including custom options and parsing the remote URL
- idempotent reruns, reruns without flags that find a custom skill directory, and replacement of generated files nobody edited
- refusing to overwrite an edited file without `--force`, `--dry-run`, and a missing content folder
- sanitizing skill names
- an installed script searching its configured folder from a checkout
- per-repo cache isolation for a copy outside any checkout
- the error when `repo_search.json` is missing
- the generated workflow with and without issues, and the issues setting carrying over on reruns

`tests/test_text_files.py` covers which extensions are indexed, plain-text files not getting markdown headings, and undecodable bytes.

`tests/test_issues.py` runs builds against a fake GitHub API served from the test process. It covers issues and comments being indexed while pull requests and bot comments are not, the `--type` filter, incremental builds fetching only changes, `--refresh-issue` dropping deleted issues and comments, full builds dropping vanished issues, checkout searches keeping published issues, and a build failing when GitHub can't be read.

The CI smoke test is the one check that runs the real model.

## Dependencies

- Python 3.10 or later.
- `fastembed==0.9.1` and `numpy>=1.26`, declared inline for uv. fastembed brings in onnxruntime, which is the bulk of the install.
- SQLite with FTS5. Python's bundled sqlite3 has had it for years.
- The model is `BAAI/bge-small-en-v1.5`: 384 dimensions, English. fastembed downloads it from Hugging Face on first use.

Changing `MODEL`, `DIM`, the chunking or the FTS schema means bumping `SCHEMA_VERSION`. Existing indexes are then rebuilt locally in checkouts, or searched keyword-only elsewhere, until the workflow publishes a new index. An index from schema 1, before issues, gets the newer columns added when it's opened, so the keyword-only fallback works on it.

## Open questions

- **Packaging.** The installer must sit next to `repo_search.py`, because it installs the copy beside it. Should it stay a single file dropped into each repo, or become an installed CLI (`uvx repo-search`) with only config in the repo? A CLI makes upgrades one command and leaves the repo cleaner. A copied file keeps working without network access to a package index, and every repo pins its own version.
- **Index hosting.** GitHub releases cost nothing and reuse repo permissions, but they tie the tool to GitHub. Supporting GitLab, or plain object storage or HTTP, would put the fetch code behind a small interface.
- **Content scope.** Should it support several content folders, include and exclude globs, or a configurable extension list? Source code needs different chunking (by function or class) and probably a code embedding model.
- **Pull requests.** PR descriptions and conversation comments could be indexed the same way as issues, behind their own setting. Review comments on code lines would need more thought.
- **Frontmatter.** The current parser only reads inline `[a, b]` lists. Block-style YAML lists are ignored. A real YAML parser adds a dependency.
- **Scale.** Brute-force vector search keeps the tool dependency-light. Past tens of thousands of chunks, an ANN index such as sqlite-vec or hnswlib would be needed.
- **Model choice.** The model is English-only and fixed in code. Making it configurable would mean recording it in config and letting the workflow's cache key follow it. The index already records which model built it.
- **Naming.** "repo-search-index" is hardcoded as the release tag, the asset and the workflow file. Making it configurable would let one repo host several indexes, such as one for docs and one for code.
