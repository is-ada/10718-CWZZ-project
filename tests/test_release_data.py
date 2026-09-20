import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from flight_delay.release_data import (download_asset, extract_verified, package_data,
                                       restore_data, safe_target, sha256)


def test_bundles_restore_exact_files_and_exclude_local_only_data(tmp_path):
    root = tmp_path / "source"
    contents = {"processed/booking/2025-01.parquet": b"features",
                "processed/labels/2025-01.parquet": b"labels",
                "interim/flights/2025-01.parquet": b"history",
                "interim/weather/2024/STATION.parquet": b"weather",
                "processed/feature_schema.json": b"{}",
                "raw/source.zip": b"do not distribute", "flight_delay.duckdb": b"local paths"}
    for name, content in contents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (root / "reports").mkdir()
    (root / "reports/summary.json").write_text(json.dumps({"generated_at_utc": "test", "flight_rows": 1, "weather_observation_rows": 1}))
    manifest_path = tmp_path / "manifest.json"
    bundles = tmp_path / "bundles"
    manifest = package_data(root, bundles, manifest_path)
    assert len(manifest["files"]) == 5
    assert len(manifest["assets"]) == 4
    restored = tmp_path / "restored"
    for asset in manifest["assets"]:
        assert sha256(bundles / asset["name"]) == asset["sha256"]
        extract_verified(bundles / asset["name"], restored,
                         [r for r in manifest["files"] if r["asset"] == asset["name"]])
    for record in manifest["files"]:
        assert (restored / record["path"]).read_bytes() == contents[record["path"]]
    restore_data(manifest_path, restored, verify_only=True)
    again = package_data(root, bundles, manifest_path)
    assert manifest["assets"] == again["assets"]
    (restored / "processed/feature_schema.json").write_text("changed")
    with pytest.raises(RuntimeError, match="modified"):
        restore_data(manifest_path, restored, verify_only=True)


@pytest.mark.parametrize("name", ["../../outside", "/absolute", "processed/../../outside", "raw/a"])
def test_unsafe_paths_are_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="Unsafe"):
        safe_target(tmp_path, name)


def _archive(tmp_path, name="processed/a.parquet", body=b"data", symlink=False):
    path = tmp_path / "test.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(name)
        if symlink:
            info.type = tarfile.SYMTYPE
            info.linkname = "../../outside"
            archive.addfile(info)
        else:
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    record = {"path": name, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    return path, record


def test_corruption_does_not_install_a_file(tmp_path):
    path, record = _archive(tmp_path)
    record["sha256"] = "0" * 64
    destination = tmp_path / "restore"
    with pytest.raises(ValueError, match="checksum"):
        extract_verified(path, destination, [record])
    assert not (destination / record["path"]).exists()


def test_existing_different_file_is_preserved(tmp_path):
    path, record = _archive(tmp_path)
    destination = tmp_path / "restore"
    target = destination / record["path"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"local work")
    with pytest.raises(FileExistsError):
        extract_verified(path, destination, [record])
    assert target.read_bytes() == b"local work"


def test_symlinks_and_missing_members_are_rejected(tmp_path):
    path, record = _archive(tmp_path, symlink=True)
    with pytest.raises(ValueError, match="Unexpected"):
        extract_verified(path, tmp_path / "restore", [record])
    path, record = _archive(tmp_path)
    extra = {**record, "path": "processed/missing.parquet"}
    with pytest.raises(ValueError, match="missing"):
        extract_verified(path, tmp_path / "restore", [record, extra])


@pytest.mark.parametrize("respects_range", [True, False])
def test_download_resumes_or_restarts_if_range_is_ignored(tmp_path, respects_range):
    payload = b"0123456789"
    path = tmp_path / "asset.tar.gz"
    path.with_suffix(".gz.part").write_bytes(payload[:3])
    record = {"name": path.name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    class Response:
        ok = True
        status_code = 206 if respects_range else 200
        headers = {"Content-Range": "bytes 3-9/10"} if respects_range else {}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def iter_content(self, size):
            yield payload[3:] if respects_range else payload

    class Session:
        def get(self, url, **kwargs):
            assert kwargs["headers"]["Range"] == "bytes=3-"
            return Response()

    download_asset(Session(), record, {"url": "https://api.github.com/example"}, path)
    assert path.read_bytes() == payload
