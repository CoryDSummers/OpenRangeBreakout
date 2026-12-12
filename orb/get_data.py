"""Download data files from a GitHub release (for Colab and graders).

Written by Claude (Dec 10), noted in AI Usage. A trimmed copy of the data-download helper
from Cory's DL project: data plumbing only, no ML.

The data is Massive market data, stored as release assets in two GitHub repos:
- CoryDSummers/orb-data, release events-v1: events.parquet (28 MB), the built events table
- CoryDSummers/ivol-data, release v1: the 150 raw <TICKER>.parquet files (2.5 GB), to
  rebuild events.parquet with `python -u -m orb.build_events`

No token is needed while the repos are public. If they are private, put a token in the
GITHUB_TOKEN environment variable or the Colab secret of that name (a classic token with
the 'repo' scope, or a fine-grained token with read access to the repo's contents).
Without a token, files come from the plain release-download links, which GitHub's API
limit of 60 anonymous requests an hour does not cover. Every file is checked against the
sha256 GitHub stores for it, and files already on disk with the right checksum are skipped.

Usage:
    python -u -m orb.get_data --repo CoryDSummers/orb-data --tag events-v1 --out data/events
    python -u -m orb.get_data --repo CoryDSummers/ivol-data --tag v1 --out data/raw
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GITHUB_API = "https://api.github.com"
TOKEN_NAME = "GITHUB_TOKEN"        # environment variable, or the name of the Colab secret


def github_token() -> str | None:
    """The token from the GITHUB_TOKEN environment variable, else from the Colab secret."""
    token = os.environ.get(TOKEN_NAME, "").strip()
    if token:
        return token
    try:
        from google.colab import userdata
    except ImportError:            # not in Colab
        return None
    try:
        return (userdata.get(TOKEN_NAME) or "").strip() or None
    except userdata.SecretNotFoundError:
        return None


def _github_get(url: str, token: str | None, accept: str = "application/vnd.github+json"):
    """GET a GitHub URL. Returns the open response (use it in a `with` block)."""
    request = urllib.request.Request(url, headers={
        "Accept": accept, "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orb-get-data"})
    if token:
        # Unredirected: an asset download redirects to signed storage, which rejects a
        # second credential. urllib drops unredirected headers on the redirect.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request)


def release_assets(repo: str, tag: str, token: str | None) -> list[dict]:
    """Every asset of release `tag` in `repo`: name, API url, size, sha256 (None if GitHub has none)."""
    try:
        with _github_get(f"{GITHUB_API}/repos/{repo}/releases/tags/{tag}", token) as response:
            release = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):   # GitHub answers 404 for a private repo you can't see
            hint = (f"that the {TOKEN_NAME} token can read it" if token else
                    f"that the repo is public (a private repo needs a {TOKEN_NAME} token)")
            sys.exit(f"GitHub refused release {tag!r} of {repo!r} (HTTP {error.code}). Check the "
                     f"repo name and tag, and {hint}.")
        raise
    assets, page = [], 1
    while True:                    # the API lists at most 100 assets per page
        url = f"{GITHUB_API}/repos/{repo}/releases/{release['id']}/assets?per_page=100&page={page}"
        with _github_get(url, token) as response:
            batch = json.load(response)
        assets += batch
        if len(batch) < 100:
            break
        page += 1
    return [{"name": a["name"], "url": a["url"], "download_url": a["browser_download_url"],
             "size": a["size"],
             "sha256": (a.get("digest") or "").removeprefix("sha256:") or None} for a in assets]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_release(repo: str, tag: str, out_dir: Path, token: str | None = None) -> list[Path]:
    """Download every .parquet asset of a release into out_dir. Returns the file paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = [a for a in release_assets(repo, tag, token) if a["name"].endswith(".parquet")]
    if not assets:
        sys.exit(f"release {tag!r} of {repo!r} has no .parquet assets")
    print(f"{repo} @ {tag}: {len(assets)} files, {sum(a['size'] for a in assets) / 1e6:,.0f} MB",
          flush=True)

    started, paths = time.time(), []
    for i, asset in enumerate(assets, start=1):
        target = out_dir / asset["name"]
        paths.append(target)
        if target.exists() and asset["sha256"] and sha256(target) == asset["sha256"]:
            continue               # already downloaded and intact
        part = target.with_name(target.name + ".part")   # a broken download never looks complete
        # With a token: the API asset URL (works for private repos). Without: the public
        # download link, which doesn't count against the anonymous API limit.
        url = asset["url"] if token else asset["download_url"]
        with _github_get(url, token, accept="application/octet-stream") as response, \
                open(part, "wb") as file:
            shutil.copyfileobj(response, file, length=1 << 20)
        if asset["sha256"] and sha256(part) != asset["sha256"]:
            part.unlink()
            sys.exit(f"{asset['name']}: sha256 does not match GitHub's digest")
        os.replace(part, target)
        if i % 25 == 0 or i == len(assets):
            print(f"  [{i}/{len(assets)}] files ready", flush=True)
    print(f"{len(paths)} files in {out_dir} ({time.time() - started:,.0f} s)", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="owner/name of the data repo")
    parser.add_argument("--tag", required=True, help="release tag")
    parser.add_argument("--out", type=Path, required=True, help="folder to save the files in")
    args = parser.parse_args()
    token = github_token()
    if token is None:
        print(f"no {TOKEN_NAME} found: downloading anonymously (public repos)", flush=True)
    download_release(args.repo, args.tag, args.out, token)


if __name__ == "__main__":
    main()
