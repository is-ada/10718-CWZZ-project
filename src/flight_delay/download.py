"""Public-source downloads, with atomic files and SHA-256 provenance."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

BTS_INDEX = "https://transtats.bts.gov/PREZIP/"
LCD_ROOT = "https://www.ncei.noaa.gov/oa/local-climatological-data/v2"
REFERENCES = {
    "lcdv2-station-list.txt": f"{LCD_ROOT}/doc/lcdv2-station-list.txt",
    "lcdv2_DOCUMENTATION.pdf": f"{LCD_ROOT}/doc/lcdv2_DOCUMENTATION.pdf",
    "isd-history.csv": "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv",
}


def log(message):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def download(url: str, path: Path, optional=False, refresh=False):
    """A manifest is a completion marker; partial downloads are never consumed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = path.with_suffix(path.suffix + ".json")
    if path.exists() and manifest.exists() and not refresh:
        info = json.loads(manifest.read_text())
        if info.get("bytes") == path.stat().st_size and info.get("url") == url:
            return info
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as r:
                if optional and r.status_code == 404:
                    return {"url": url, "status": "not_available", "http_status": 404}
                r.raise_for_status()
                part = path.with_suffix(path.suffix + ".part")
                h = hashlib.sha256()
                with part.open("wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        h.update(chunk)
                        f.write(chunk)
                if path.suffix == ".zip":
                    with zipfile.ZipFile(part) as z:
                        if z.testzip() is not None:
                            raise ValueError(f"Invalid ZIP CRC: {url}")
                info = {
                    "url": url, "path": str(path), "bytes": part.stat().st_size,
                    "sha256": h.hexdigest(), "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "last_modified": r.headers.get("Last-Modified"), "status": "downloaded",
                }
                part.replace(path)
                manifest.write_text(json.dumps(info, indent=2) + "\n")
                return info
        except (requests.RequestException, ValueError, zipfile.BadZipFile):
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 16))


def download_bts(root: Path, config: dict):
    index = root / "raw/reference/bts_index.html"
    download(BTS_INDEX, index, refresh=True)
    names = sorted(set(re.findall(
        r"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_\d{4}_\d{1,2}\.zip",
        index.read_text(), flags=re.I)))
    months = []
    for name in names:
        year, month = map(int, re.search(r"(\d{4})_(\d{1,2})\.zip$", name).groups())
        if config["start_year"] <= year <= config["end_year"]:
            months.append((year, month, name))
    months.sort()
    if not months:
        raise RuntimeError("BTS directory contained no archives for the configured period")
    expected = {(y, m) for y in range(config["start_year"], config["end_year"]) for m in range(1, 13)}
    latest_year, latest_month, _ = months[-1]
    expected.update((latest_year, m) for m in range(1, latest_month + 1))
    missing = expected - {(y, m) for y, m, _ in months}
    if missing:
        raise RuntimeError(f"Missing required historical BTS months: {sorted(missing)}")
    log(f"BTS: {len(months)} monthly archives, through {months[-1][:2]}")
    def one(item):
        year, month, name = item
        result = download(BTS_INDEX + name, root / "raw/bts" / name)
        log(f"BTS {year}-{month:02d}: {result['bytes'] / 1e6:.1f} MB ready")
        return {"year": year, "month": month, **result}
    with cf.ThreadPoolExecutor(max_workers=config["download_workers"]) as pool:
        results = list(pool.map(one, months))
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports/bts_download_manifest.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, url in REFERENCES.items():
        download(url, root / "raw/reference" / name)
    return results
