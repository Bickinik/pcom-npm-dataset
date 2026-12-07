"""Fetch security-related issues and pull requests (by title) for the packages' repositories.

    python -m npmdata.fetch_github_security data_full/training_data.sqlite [more.sqlite ...]

One GitHub search per repository: issues and pull requests created on or after --since whose
title contains one of KEYWORDS. Only titles are searched, because issue bodies are often edited
later (for example to add an advisory id). Stores one file per repository in
cache/github_security/. Stop and rerun at any time: finished repositories are skipped.
Needs GITHUB_TOKEN; the search API allows 30 requests per minute.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import urllib.error
from datetime import date
from pathlib import Path
from urllib.parse import quote

from .fetch_github import package_names, repositories
from .sources import github_get

log = logging.getLogger(__name__)

KEYWORDS = ["security", "vulnerability", "CVE", "XSS", "injection", "pollution"]
PAUSE = 2.1  # seconds between searches (30 per minute)
MAX_PAGES = 10  # the search API returns at most 1,000 results


TITLE = re.compile("|".join(KEYWORDS), re.IGNORECASE)


def search_url(repo: str, since: date) -> str:
    # The advanced search allows the nested OR; it also matches bodies, so titles are
    # filtered again in fetch().
    terms = " OR ".join(KEYWORDS)
    query = f"repo:{repo} (is:issue OR is:pr) created:>={since} in:title ({terms})"
    return f"https://api.github.com/search/issues?q={quote(query)}&per_page=100&advanced_search=true"


def slim(item: dict) -> dict:
    return {
        "number": item["number"],
        "pr": "pull_request" in item,
        "created_at": item["created_at"],
        "closed_at": item.get("closed_at"),
        "title": item.get("title") or "",
        "labels": sorted(label.get("name", "") for label in item.get("labels") or []),
    }


def fetch(repo: str, since: date, token: str) -> dict:
    url, items, pages, found, total = search_url(repo, since), [], 0, True, 0
    while url and pages < MAX_PAGES:
        try:
            data, url = github_get(url, token)
        except urllib.error.HTTPError as err:
            if err.code == 422:  # repository cannot be searched (missing, renamed or private)
                found = False
                break
            raise
        pages += 1
        time.sleep(PAUSE)
        if data is None:
            found = False
            break
        total = data.get("total_count", 0)
        items += [slim(i) for i in data.get("items", []) if TITLE.search(i.get("title") or "")]
    return {"repo": repo, "found": found, "since": str(since), "keywords": KEYWORDS,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_count": total, "truncated": pages >= MAX_PAGES and bool(url), "items": items}


def cache_path(cache_dir: Path, repo: str, since: date) -> Path:
    return cache_dir / "github_security" / f"{quote(repo, safe='')}_since_{since}.json"


def resolve_renames(folder: Path, token: str) -> dict:
    """Search again under the new name for repositories that were not found.

    The search API does not follow renames, the repos API does. Each file gets
    "resolved_to": the new name, or None if the repository is gone or was not renamed.
    """
    counts = {"checked": 0, "renamed": 0, "gone": 0, "same_name": 0, "with_items": 0}
    for path in sorted(folder.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["found"] or "resolved_to" in doc:
            continue
        repo = doc["repo"]
        try:
            data, _ = github_get(f"https://api.github.com/repos/{repo}", token)
        except urllib.error.HTTPError as err:
            if err.code != 403:  # 403: access blocked (for example terms of service) = gone
                log.warning("%s failed: HTTP %d", repo, err.code)
                continue
            data = None
        new = data.get("full_name") if data else None
        counts["checked"] += 1
        if new and new.lower() != repo.lower():
            try:
                doc = fetch(new, date.fromisoformat(doc["since"]), token)
            except Exception as exc:  # keep going; rerun to retry
                log.warning("%s -> %s failed: %s: %s", repo, new, type(exc).__name__, exc)
                continue
            doc["repo"], doc["resolved_to"] = repo, new
            counts["renamed"] += 1
            counts["with_items"] += bool(doc["items"])
        else:
            doc["resolved_to"] = None
            counts["same_name" if new else "gone"] += 1
        path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
        if counts["checked"] % 100 == 0:
            log.info("renames %s", counts)
    log.info("renames %s", counts)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", type=Path, help="training_data.sqlite files")
    parser.add_argument("--cache", default=Path("cache"), type=Path,
                        help="cache folder with the registry documents")
    parser.add_argument("--out", type=Path, help="output cache folder (default: --cache)")
    parser.add_argument("--since", default=date(2024, 10, 1), type=date.fromisoformat)
    parser.add_argument("--max-repos", type=int, help="smoke test: only the first N repositories")
    parser.add_argument("--resolve-renames", action="store_true",
                        help="only search again under the new name for repositories not found")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("GITHUB_TOKEN is not set (the search API needs it)")
    if args.resolve_renames:
        resolve_renames((args.out or args.cache) / "github_security", token)
        return
    repos = sorted(repositories(package_names(args.datasets), args.cache))
    if args.max_repos:
        repos = repos[:args.max_repos]
    log.info("%d GitHub repositories", len(repos))
    counts = {"done": 0, "cached": 0, "missing": 0, "with_items": 0, "failed": 0}
    for n, repo in enumerate(repos, 1):
        path = cache_path(args.out or args.cache, repo, args.since)
        if path.exists():
            counts["cached"] += 1
            continue
        try:
            doc = fetch(repo, args.since, token)
        except Exception as exc:  # keep going; rerun to retry
            counts["failed"] += 1
            log.warning("%s failed: %s: %s", repo, type(exc).__name__, exc)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
        counts["done"] += 1
        counts["missing"] += not doc["found"]
        counts["with_items"] += bool(doc["items"])
        if n % 100 == 0 or n == len(repos):
            log.info("%d/%d repositories %s", n, len(repos), counts)


if __name__ == "__main__":
    main()
