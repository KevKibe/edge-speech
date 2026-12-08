"""Download Common Voice Scripted Speech 27.0 from the Mozilla Data Collective (MDC).

    uv run scripts/download_cv.py --languages sw ha yo   # today's batch
    uv run scripts/download_cv.py                        # every language in configs/languages.yaml
    uv run scripts/download_cv.py --status               # what's downloaded; no API key needed

Needs MDC_API_KEY in .env (create one at https://mozilladatacollective.com/profile/credentials).

For each locale: look up its MDC dataset by the ID pinned in DATASET_IDS (GET /api/datasets/{id}),
or, for a locale without one, search for "Common Voice Scripted Speech 27.0 - <Language>" (GET
/api/datasets, filtered by locale); then ask for a presigned URL (POST /api/datasets/{id}/download),
stream it to data/cv27/archives/ (resuming with HTTP Range, and asking for a fresh URL when one
expires), verify the SHA-256 checksum, and extract it to data/cv27/{locale}/.

Limits:
- MDC allows 7 dataset downloads per day per organization, reset at midnight UTC. On HTTP 429
  the script stops, keeps any partial download for next time, and says how many are left.
- HTTP 403 means the dataset's terms haven't been accepted in the MDC web UI (the API can't
  accept them). Those locales are listed and the rest continue.
Locales already extracted are skipped, so re-running only does what's missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from edge_speech.config import REPO_ROOT, load_registry

API = "https://mozilladatacollective.com/api"
DATASET_PREFIX = "Common Voice Scripted Speech 27.0"
DAILY_LIMIT = 7
DATA_ROOT = REPO_ROOT / "data" / "cv27"
ARCHIVES = DATA_ROOT / "archives"
COMPLETE_MARKER = ".complete"
CHUNK = 8 * 1024 * 1024
MAX_ATTEMPTS = 8
USER_AGENT = "edge-speech-cv-downloader/1.0"

# MDC dataset IDs (the last part of https://mozilladatacollective.com/datasets/<id>), by locale.
# Locales not listed here are found by searching for DATASET_PREFIX.
DATASET_IDS = {
    "af": "cmu5owut000ysmi072q67e3qy",
    "am": "cmu5p8lx400zwmi07jbi3c13l",
    "bas": "cmu61xynu00n7nq079r4v8398",
    "luo": "cmu5wfvfn00bso107clj45iop",
    "dyu": "cmu5oe3ga00xumi07d79rri1k",
    "eko": "cmu61bo5e00l1nq071i6qgp45",
}


class QuotaExceeded(Exception):
    pass


class AccessDenied(Exception):
    pass


@dataclass
class Dataset:
    id: str
    slug: str
    name: str
    locale: str
    size: int
    checksum: str
    filename: str


def api(method: str, path: str, key: str | None = None, params: dict[str, Any] | None = None) -> Any:
    url = f"{API}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params, doseq=True)
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, method=method, headers=headers, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        if exc.code == 429:
            raise QuotaExceeded(body) from exc
        if exc.code in (402, 403):
            raise AccessDenied(f"HTTP {exc.code}: {body}") from exc
        if exc.code == 401:
            sys.exit(f"MDC rejected the API key (HTTP 401): {body}. Check MDC_API_KEY in .env.")
        raise RuntimeError(f"{method} {path}: HTTP {exc.code}: {body}") from exc


def find_dataset(locale: str) -> Dataset:
    if locale in DATASET_IDS:
        item = api("GET", f"/datasets/{DATASET_IDS[locale]}")
        if item.get("locale") != locale or not str(item.get("name", "")).startswith(DATASET_PREFIX):
            raise RuntimeError(f"{locale}: dataset {DATASET_IDS[locale]} is {item.get('name')!r} "
                               f"(locale {item.get('locale')}), not a '{DATASET_PREFIX}' dataset for {locale}")
    else:
        params = {"q": DATASET_PREFIX, "locale": locale, "limit": 50}
        items = api("GET", "/datasets", params=params).get("items", [])
        matches = [i for i in items if i.get("locale") == locale and str(i.get("name", "")).startswith(DATASET_PREFIX)]
        if len(matches) != 1:
            names = [i.get("name") for i in matches]
            raise RuntimeError(f"{locale}: expected one '{DATASET_PREFIX}' dataset, found {len(matches)}: {names}; "
                               "add its ID to DATASET_IDS")
        item = matches[0]
    return Dataset(
        id=item["id"], slug=item["slug"], name=item["name"], locale=locale, size=int(item["sizeBytes"]),
        checksum=str(item["checksum"]).lower(), filename=item["filename"],
    )


def presigned_url(dataset: Dataset, key: str) -> tuple[str, datetime]:
    info = api("POST", f"/datasets/{dataset.id}/download", key=key)
    expires = datetime.fromisoformat(str(info["expiresAt"]).replace("Z", "+00:00"))
    checksum = str(info.get("checksum") or "").lower()
    if checksum and checksum != dataset.checksum:
        raise RuntimeError(f"{dataset.locale}: download checksum {checksum} differs from listing {dataset.checksum}")
    return info["downloadUrl"], expires


def _progress(locale: str, have: int, total: int, started: float, start_bytes: int) -> None:
    rate = (have - start_bytes) / max(time.monotonic() - started, 1e-6) / 1e6
    print(f"\r  {locale}: {have / 1e9:7.2f} / {total / 1e9:.2f} GB ({100 * have / total:5.1f}%, {rate:5.1f} MB/s)",
          end="", flush=True)


def stream(dataset: Dataset, key: str, part: Path) -> None:
    """Download to `part`, resuming with Range; on an expired URL, request a new one and resume."""
    url, expires = presigned_url(dataset, key)
    attempts = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= dataset.size:
            break
        if datetime.now(timezone.utc) >= expires - timedelta(seconds=30):
            print(f"\n  {dataset.locale}: download URL expired; requesting a new one")
            url, expires = presigned_url(dataset, key)
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": USER_AGENT})
        started, start_bytes = time.monotonic(), have
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if have and response.status != 206:
                    raise RuntimeError(f"server ignored the Range request (HTTP {response.status})")
                with open(part, "ab") as f:
                    last = 0.0
                    while chunk := response.read(CHUNK):
                        f.write(chunk)
                        have += len(chunk)
                        if time.monotonic() - last > 2:
                            _progress(dataset.locale, have, dataset.size, started, start_bytes)
                            last = time.monotonic()
            _progress(dataset.locale, have, dataset.size, started, start_bytes)
            attempts = 0
        except urllib.error.HTTPError as exc:
            attempts += 1
            if exc.code in (400, 401, 403):  # presigned URL expired or was revoked
                print(f"\n  {dataset.locale}: storage returned HTTP {exc.code}; requesting a new URL")
                url, expires = presigned_url(dataset, key)
            elif attempts >= MAX_ATTEMPTS:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            attempts += 1
            if attempts >= MAX_ATTEMPTS:
                raise RuntimeError(f"{dataset.locale}: giving up after {attempts} attempts: {exc}") from exc
            wait = min(60, 2**attempts)
            print(f"\n  {dataset.locale}: {exc}; retrying in {wait}s")
            time.sleep(wait)
    print()
    if part.stat().st_size != dataset.size:
        raise RuntimeError(f"{dataset.locale}: got {part.stat().st_size} bytes, expected {dataset.size}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def extract(archive: Path, dataset: Dataset) -> Path:
    target = DATA_ROOT / dataset.locale
    tmp = DATA_ROOT / f".extract-{dataset.locale}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    print(f"  {dataset.locale}: extracting {archive.name}")
    with tarfile.open(archive, "r:*") as tar:
        tar.extractall(tmp, filter="data")  # refuses absolute paths, .. and links out of tmp
    found = sorted(tmp.rglob("test.tsv"), key=lambda p: (p.parent.name != dataset.locale, len(p.parts)))
    if not found:
        raise RuntimeError(f"{dataset.locale}: no test.tsv in {archive.name}")
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(found[0].parent), target)
    shutil.rmtree(tmp, ignore_errors=True)
    marker = {
        "dataset_id": dataset.id, "slug": dataset.slug, "name": dataset.name, "filename": dataset.filename,
        "sha256": dataset.checksum, "size_bytes": dataset.size, "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    (target / COMPLETE_MARKER).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    return target


def download_one(locale: str, key: str, delete_archive: bool) -> None:
    dataset = find_dataset(locale)
    archive = ARCHIVES / dataset.filename
    part = archive.with_name(archive.name + ".part")
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"{locale}: {dataset.name} ({dataset.size / 1e9:.2f} GB)"
              + (f", resuming at {part.stat().st_size / 1e9:.2f} GB" if part.exists() else ""))
        stream(dataset, key, part)
        print(f"  {locale}: verifying SHA-256")
        digest = sha256(part)
        if digest != dataset.checksum:
            part.rename(part.with_name(part.name + ".bad"))
            raise RuntimeError(f"{locale}: checksum mismatch (got {digest}, expected {dataset.checksum})")
        part.rename(archive)
    else:
        print(f"{locale}: archive already downloaded and verified: {archive.name}")
    target = extract(archive, dataset)
    if delete_archive:
        archive.unlink()
    print(f"  {locale}: done -> {target}")


def is_downloaded(locale: str) -> bool:
    return (DATA_ROOT / locale / COMPLETE_MARKER).is_file()


def _until_midnight_utc() -> str:
    now = datetime.now(timezone.utc)
    reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    minutes = int((reset - now).total_seconds() // 60)
    return f"{minutes // 60}h {minutes % 60:02d}m"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--languages", nargs="+", help="Common Voice locales (default: all in configs/languages.yaml)")
    p.add_argument("--status", action="store_true", help="show what's downloaded and exit")
    p.add_argument("--delete-archives", action="store_true", help="delete each .tar.gz after extracting it")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    languages = load_registry().languages
    wanted = args.languages or list(languages)
    unknown = [locale for locale in wanted if locale not in languages]
    if unknown:
        sys.exit(f"not in configs/languages.yaml: {unknown}")
    todo = [locale for locale in wanted if not is_downloaded(locale)]
    done = [locale for locale in wanted if is_downloaded(locale)]

    if args.status:
        print(f"downloaded ({len(done)}): {' '.join(done) or '-'}")
        print(f"missing    ({len(todo)}): {' '.join(todo) or '-'}")
        return 0
    if done:
        print(f"already downloaded, skipping: {' '.join(done)}")
    if not todo:
        print("nothing to download")
        return 0

    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("MDC_API_KEY")
    if not key:
        sys.exit("MDC_API_KEY is not set: add it to .env (never commit .env)")

    needs_terms: list[str] = []
    failed: list[str] = []
    for number, locale in enumerate(todo):
        try:
            download_one(locale, key, args.delete_archives)
        except AccessDenied as exc:
            print(f"{locale}: access denied ({exc}); accept the dataset's terms in the MDC web UI")
            needs_terms.append(locale)
        except QuotaExceeded:
            left = [loc for loc in todo[number:] if not is_downloaded(loc)]
            print(f"\nDaily download limit reached ({DAILY_LIMIT} per organization per day; resets at midnight UTC, "
                  f"in {_until_midnight_utc()}). {len(left)} language(s) left: {' '.join(left)}")
            print("Partial downloads are kept and resume on the next run.")
            _report(needs_terms, failed)
            return 3
        except (RuntimeError, OSError, tarfile.TarError, urllib.error.URLError) as exc:
            print(f"{locale}: failed: {exc}")
            failed.append(locale)
    _report(needs_terms, failed)
    return 1 if failed or needs_terms else 0


def _report(needs_terms: list[str], failed: list[str]) -> None:
    if needs_terms:
        print(f"\nAccept the terms in the MDC web UI, then re-run, for: {' '.join(needs_terms)}")
    if failed:
        print(f"Failed (re-run to retry): {' '.join(failed)}")


if __name__ == "__main__":
    sys.exit(main())
