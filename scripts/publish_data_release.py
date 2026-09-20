#!/usr/bin/env python
"""Upload resumable data bundles to a draft; publish only after every digest matches."""
import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.download import log
from flight_delay.release_data import RELEASE_TAG, check_response, github_session, sha256


class ProgressReader:
    def __init__(self, source, name):
        self.source, self.name = source, name
        self.size = source.seek(0, 2)
        source.seek(0)
        self.last_log = time.monotonic()

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __len__(self):
        return self.size

    def read(self, size=-1):
        chunk = self.source.read(size)
        if time.monotonic() - self.last_log >= 25:
            log(f"Uploading {self.name}: {self.source.tell()/self.size:.0%}")
            self.last_log = time.monotonic()
        return chunk


def publish(manifest_path, assets_dir, *, workers=2, publish_now=False):
    manifest_path, assets_dir = Path(manifest_path), Path(assets_dir)
    manifest = json.loads(manifest_path.read_text())
    repository, tag = manifest["repository"], manifest["tag"]
    session = github_session(repository)
    base = f"https://api.github.com/repos/{repository}"
    releases = check_response(session.get(base + "/releases", params={"per_page": 100}, timeout=30)).json()
    release = next((r for r in releases if r["tag_name"] == tag), None)
    body = (f"Prepared BTS/NOAA LCDv2 data snapshot.\n\n"
            f"- {manifest['flight_rows']:,} flights, January 2016–June 2026; 372 airports.\n"
            f"- {manifest['weather_observation_rows']:,} cleaned hourly weather observations.\n"
            f"- {manifest['unpacked_bytes']/1024**3:.2f} GiB restored; {manifest['download_bytes']/1024**3:.2f} GiB download.\n"
            "- features bundles: booking/travel-day features and separate labels, by year.\n"
            "- history bundles: normalized flights and weather required for selectable booking times.\n"
            "- metadata bundle: airport mapping, feature schema, LLM inputs, and examples.\n\n"
            "After cloning and installing the project, run `python scripts/download_prepared_data.py`. "
            "It uses existing Git HTTPS credentials or `GH_TOKEN` for private-repository access, "
            "verifies every SHA-256, and recreates the local DuckDB catalog. "
            "`--profile models` restores only the precomputed model snapshots.\n\n"
            "`manifest.json` lists every restored file and archive checksum. The same manifest "
            f"is committed as `data/releases/{tag}.json`; `SHA256SUMS` checks the release attachments.\n\n"
            "Source ZIP/CSV downloads are reproducible from BTS/NOAA and are not duplicated here. "
            "Publication-lag assumptions and retrospective-source limitations are documented in "
            "`docs/data_guide.md` and `docs/data_guide_zh.md`.")
    if release is None:
        release = check_response(session.post(base + "/releases", json={
            "tag_name": tag, "target_commitish": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "name": "Prepared flight and weather data — 2016–2026 snapshot", "body": body,
            "draft": True, "prerelease": False}, timeout=30)).json()
        log(f"Created draft release {tag}")
    expected = [{"name": asset["name"], "bytes": asset["bytes"], "sha256": asset["sha256"]} for asset in manifest["assets"]]
    if (assets_dir / "manifest.json").read_bytes() != manifest_path.read_bytes():
        raise RuntimeError("Committed manifest and packaged manifest differ")
    for name in ["manifest.json", "SHA256SUMS"]:
        path = assets_dir / name
        expected.append({"name": name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    existing = {asset["name"]: asset for asset in check_response(session.get(release["assets_url"], params={"per_page": 100}, timeout=30)).json()}

    def matches(remote, item):
        return (remote.get("state") == "uploaded" and remote["size"] == item["bytes"]
                and remote.get("digest") == "sha256:" + item["sha256"])

    def one(item):
        local = assets_dir / item["name"]
        if local.stat().st_size != item["bytes"] or sha256(local) != item["sha256"]:
            raise RuntimeError(f"Local bundle changed: {item['name']}")
        client = requests.Session()
        client.headers.update(session.headers)
        remote = existing.get(item["name"])
        for attempt in range(5):
            if remote:
                if matches(remote, item):
                    log(f"Remote checksum verified: {item['name']}")
                    return remote
                if remote.get("state") == "starter" and release["draft"]:
                    check_response(client.delete(remote["url"], timeout=30))
                else:
                    raise RuntimeError(f"Existing release asset has different content: {item['name']}")
            if not release["draft"]:
                raise RuntimeError("Refusing to modify a published data snapshot")
            try:
                log(f"Uploading {item['name']}: {item['bytes']/1024**2:.1f} MiB")
                with local.open("rb") as source:
                    response = client.post(release["upload_url"].split("{")[0], params={"name": item["name"]},
                                           headers={"Content-Type": "application/octet-stream"},
                                           data=ProgressReader(source, item["name"]), timeout=(30, 300))
                check_response(response)
                remote = response.json()
                if not matches(remote, item):
                    raise RuntimeError(f"GitHub digest verification failed: {item['name']}")
                log(f"Uploaded and verified {item['name']}")
                return remote
            except (requests.RequestException, RuntimeError) as exc:
                log(f"Upload attempt {attempt+1} failed for {item['name']} ({type(exc).__name__})")
                if attempt == 4:
                    raise RuntimeError(f"Upload failed after retries: {item['name']}") from None
                time.sleep(min(2**attempt, 16))
                current = check_response(client.get(release["assets_url"], params={"per_page": 100}, timeout=30)).json()
                remote = next((asset for asset in current if asset["name"] == item["name"]), None)

    # Small metadata first establishes authenticated upload before sending gigabytes.
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        uploaded = list(pool.map(one, sorted(expected, key=lambda item: item["bytes"])))
    refreshed = check_response(session.get(release["assets_url"], params={"per_page": 100}, timeout=30)).json()
    actual = {asset["name"]: asset for asset in refreshed}
    if set(actual) != {item["name"] for item in expected} or not all(matches(actual[item["name"]], item) for item in expected):
        raise RuntimeError("Remote asset inventory does not match the complete manifest")
    if publish_now and release["draft"]:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        remote_head = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/main"], text=True).split()[0]
        if remote_head != commit:
            raise RuntimeError("Push the release code/manifest commit to origin/main before publishing")
        release = check_response(session.patch(release["url"], json={"draft": False, "target_commitish": commit,
                                  "body": body, "make_latest": "true"}, timeout=30)).json()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "release_url": release["html_url"],
              "tag": tag, "draft": release["draft"], "assets": len(uploaded),
              "bytes": sum(asset["size"] for asset in uploaded), "all_server_sha256_verified": True}
    (assets_dir / "upload_status.json").write_text(json.dumps(report, indent=2) + "\n")
    log(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=RELEASE_TAG)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--publish", action="store_true", help="Publish after verifying all assets and the pushed code commit")
    args = parser.parse_args()
    publish(ROOT / "data/releases" / (args.tag + ".json"), ROOT / "data/release_assets" / args.tag,
            workers=args.workers, publish_now=args.publish)
