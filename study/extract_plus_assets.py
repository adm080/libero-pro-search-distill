"""Safely unpack the official asset archive, removing its publisher-specific prefix."""
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile

from benchmark_runtime import ROOT


def main():
    manifest = json.loads((ROOT / "downloads/libero-plus/verified-manifest.json").read_text())
    archive = ROOT / "downloads/libero-plus/assets.zip"
    target = (ROOT / "vendor/LIBERO-plus/libero/libero/assets").resolve()
    target.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with zipfile.ZipFile(archive) as source:
        prefix = source.namelist()[0]
        assert prefix.endswith("/assets/")
        count = size = 0
        for item in source.infolist():
            assert item.filename.startswith(prefix)
            rel = PurePosixPath(item.filename[len(prefix):])
            assert not rel.is_absolute() and ".." not in rel.parts
            dest = target.joinpath(*rel.parts).resolve()
            assert dest == target or target in dest.parents
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Existing complete files permit resumption after an interrupted extraction.
            if not dest.exists() or dest.stat().st_size != item.file_size:
                with source.open(item) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            count += 1
            size += item.file_size
            if count % 10000 == 0:
                print(f"EXTRACTED {count:,} files, {size:,} bytes", flush=True)
    result = {"archive_sha256": manifest["files"][0]["sha256"], "target": str(target),
              "files": count, "bytes": size, "seconds": time.perf_counter() - start}
    (ROOT / "downloads/libero-plus/extraction.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
