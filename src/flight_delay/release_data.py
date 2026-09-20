"""Versioned GitHub Release data bundles with per-file SHA-256 verification."""
from __future__ import annotations

import concurrent.futures as cf
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import time

import requests

from .download import log

REPOSITORY = "is-ada/10718-CWZZ-project"
RELEASE_TAG = "data-2026-09-19-v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def github_session(repository=REPOSITORY):
    """Use existing credentials in memory; never write tokens to logs or files."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("repository must be owner/name")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        try:
            result = subprocess.run(
                ["git", "credential", "fill"],
                input=f"protocol=https\nhost=github.com\npath={repository}.git\n\n",
                text=True, capture_output=True, timeout=30,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
            if result.returncode == 0:
                token = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line).get("password")
        except (OSError, subprocess.TimeoutExpired):
            pass
    session = requests.Session()
    session.headers.update({"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    return session


def check_response(response):
    if not response.ok:
        # Do not include signed redirect URLs, authorization headers, or tokens.
        raise RuntimeError(f"GitHub HTTP {response.status_code}. For a private repository, authenticate with a repository-authorized Git credential or GH_TOKEN.")
    return response


def _group(path):
    parts = path.parts
    if parts[0] == "processed" and parts[1] in ("booking", "travel_day", "labels"):
        return "features", int(path.stem[:4])
    if parts[:2] == ("interim", "flights"):
        return "history", int(path.stem[:4])
    if parts[:2] == ("interim", "weather"):
        return "history", int(parts[2])
    return "metadata", None


def package_data(root, output, manifest_path, *, tag=RELEASE_TAG, repository=REPOSITORY, workers=2):
    """Bundle all processed and interim data, preserving portable relative paths."""
    root, output, manifest_path = Path(root), Path(output), Path(manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for folder in ("processed", "interim"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink: {path}")
            if path.is_file():
                if path.suffix == ".part":
                    raise ValueError(f"Incomplete source: {path}")
                grouped.setdefault(_group(path.relative_to(root)), []).append(path)
    if not grouped:
        raise RuntimeError("No processed data found")

    def one(item):
        (kind, year), paths = item
        name = f"cwzz-{kind}{'-'+str(year) if year else ''}.tar.gz"
        destination = output / name
        partial = destination.with_suffix(destination.suffix + ".part")
        records = []
        log(f"Packaging {name}: {len(paths)} files")
        with partial.open("wb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
                    for path in paths:
                        relative = path.relative_to(root).as_posix()
                        before = path.stat()
                        info = archive.gettarinfo(str(path), arcname=relative)
                        info.uid = info.gid = info.mtime = 0
                        info.uname = info.gname = ""
                        info.mode = 0o644
                        checksum = sha256(path)
                        with path.open("rb") as source:
                            archive.addfile(info, source)
                        after = path.stat()
                        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                            raise RuntimeError(f"Source changed while packaging: {relative}")
                        records.append({"path": relative, "bytes": before.st_size, "sha256": checksum, "asset": name})
        if partial.stat().st_size >= 2 * 1024**3:
            raise ValueError(f"{name} exceeds GitHub's per-asset limit; use smaller bundles")
        partial.replace(destination)
        asset = {"name": name, "kind": kind, "year": year, "bytes": destination.stat().st_size,
                 "sha256": sha256(destination), "file_count": len(records),
                 "unpacked_bytes": sum(record["bytes"] for record in records),
                 "download_url": f"https://github.com/{repository}/releases/download/{tag}/{name}"}
        log(f"Packaged {name}: {asset['bytes']/1024**2:.1f} MiB")
        return asset, records

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, sorted(grouped.items(), key=lambda item: str(item[0]))))
    summary = json.loads((root / "reports/summary.json").read_text())
    manifest = {"format_version": 1, "repository": repository, "tag": tag,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_snapshot_generated_at_utc": summary["generated_at_utc"],
                "flight_rows": summary["flight_rows"], "weather_observation_rows": summary["weather_observation_rows"],
                "contents": "All processed/ and interim/ files. Original publisher downloads, local logs, and absolute-path DuckDB catalogs are excluded.",
                "assets": [asset for asset, _ in results],
                "files": [record for _, records in results for record in records]}
    manifest["download_bytes"] = sum(asset["bytes"] for asset in manifest["assets"])
    manifest["unpacked_bytes"] = sum(record["bytes"] for record in manifest["files"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(manifest_path, output / "manifest.json")
    checksums = [(asset["sha256"], asset["name"]) for asset in manifest["assets"]]
    checksums.append((sha256(output / "manifest.json"), "manifest.json"))
    (output / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for digest, name in checksums))
    log(f"Manifest: {len(manifest['assets'])} bundles, {len(manifest['files'])} files, {manifest['download_bytes']/1024**3:.2f} GiB")
    return manifest


def safe_target(root, relative):
    """Only declared dataset files may be written, never links or path traversal."""
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] not in ("processed", "interim"):
        raise ValueError(f"Unsafe dataset path: {relative}")
    root = Path(root).resolve()
    target = root.joinpath(*path.parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Dataset path escapes destination: {relative}")
    return target


def file_matches(path, record):
    return path.is_file() and path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"]


def extract_verified(archive_path, root, records):
    """Verify each regular member before atomically replacing its destination."""
    expected = {record["path"]: record for record in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate manifest paths")
    seen = set()
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise ValueError(f"Unexpected archive member: {member.name}")
            record = expected[member.name]
            if member.size != record["bytes"]:
                raise ValueError(f"Wrong member size: {member.name}")
            target = safe_target(root, member.name)
            seen.add(member.name)
            if target.is_symlink():
                raise ValueError(f"Refusing a symlink destination: {member.name}")
            if file_matches(target, record):
                continue
            if target.exists():
                raise FileExistsError(f"Existing file differs from release: {target}. Use a fresh --data-dir to preserve it.")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".release-part")
            digest = hashlib.sha256()
            with archive.extractfile(member) as source, partial.open("wb") as out:
                for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                    out.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                partial.unlink()
                raise ValueError(f"File checksum failed: {member.name}")
            partial.replace(target)
    if seen != set(expected):
        raise ValueError("Archive is missing declared files")


def download_asset(session, asset, remote, path):
    """Resume interrupted network transfers; trust only the manifest checksum."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if file_matches(path, asset):
        return
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= asset["bytes"]:
            if offset == asset["bytes"] and sha256(partial) == asset["sha256"]:
                partial.replace(path)
                return
            partial.unlink()
            offset = 0
        headers = {"Accept": "application/octet-stream"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with session.get(remote["url"], headers=headers, stream=True, timeout=(30, 180)) as response:
                check_response(response)
                append = offset and response.status_code == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned an inconsistent byte range")
                with partial.open("ab" if append else "wb") as out:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        out.write(chunk)
            if not file_matches(partial, asset):
                raise ValueError(f"Asset checksum failed: {asset['name']}")
            partial.replace(path)
            return
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise RuntimeError(f"Failed downloading {asset['name']} after 5 attempts") from None
            time.sleep(min(2**attempt, 16))


def restore_data(manifest_path, root, *, profile="all", verify_only=False, keep_archives=False):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["format_version"] != 1 or profile not in ("all", "models"):
        raise ValueError("Unsupported manifest or profile")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", manifest["tag"]) or manifest["tag"] in (".", ".."):
        raise ValueError("Unsafe release tag")
    for asset in manifest["assets"]:
        if Path(asset["name"]).name != asset["name"] or not asset["name"].endswith(".tar.gz"):
            raise ValueError("Unsafe asset filename")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    assets = [asset for asset in manifest["assets"] if profile == "all" or asset["kind"] != "history"]
    selected_names = {asset["name"] for asset in assets}
    records = [record for record in manifest["files"] if record["asset"] in selected_names]
    # Validate every destination before making network requests or writing files.
    for record in records:
        safe_target(root, record["path"])
    if verify_only:
        failures = [record["path"] for record in records if not file_matches(safe_target(root, record["path"]), record)]
        if failures:
            raise RuntimeError(f"{len(failures)} files are missing or modified; examples: {failures[:5]}")
        log(f"Verified {len(records):,} files against the committed manifest")
        return
    session = github_session(manifest["repository"])
    base = f"https://api.github.com/repos/{manifest['repository']}"
    release = check_response(session.get(f"{base}/releases/tags/{manifest['tag']}", timeout=30)).json()
    remote_assets = check_response(session.get(release["assets_url"], params={"per_page": 100}, timeout=30)).json()
    remote = {asset["name"]: asset for asset in remote_assets}
    for asset in assets:
        members = [record for record in records if record["asset"] == asset["name"]]
        if all(file_matches(safe_target(root, record["path"]), record) for record in members):
            log(f"Already verified: {asset['name']}")
            continue
        if asset["name"] not in remote or remote[asset["name"]]["size"] != asset["bytes"]:
            raise RuntimeError(f"Release is incomplete: {asset['name']}")
        archive = root / ".release-cache" / manifest["tag"] / asset["name"]
        log(f"Downloading {asset['name']}: {asset['bytes']/1024**2:.1f} MiB")
        download_asset(session, asset, remote[asset["name"]], archive)
        extract_verified(archive, root, members)
        log(f"Restored and verified {len(members)} files from {asset['name']}")
        if not keep_archives:
            archive.unlink()
    if profile == "all":
        from .features import create_database
        create_database(root)
    else:
        # A smaller catalog supports existing model snapshots without history data.
        from .features import connect, sqlstr
        with connect(root / "flight_delay.duckdb") as con:
            for name, folder in [("labels", "labels"), ("booking_features", "booking"), ("travel_day_features", "travel_day")]:
                con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sqlstr((root / 'processed' / folder / '*.parquet').resolve())})")
    log(f"Dataset ready at {root.resolve()} ({profile} profile)")
