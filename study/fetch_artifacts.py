"""Download public, revision-pinned benchmark/model artifacts and verify hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent


def fetch(url, target, size=None, sha256=None, git_sha1=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".partial")
    if not target.exists():
        for attempt in range(6):
            offset = part.stat().st_size if part.exists() else 0
            if size is not None and offset == size:
                break
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    append = offset > 0 and response.status == 206
                    if offset and not append:
                        offset = 0
                    with part.open("ab" if append else "wb") as f:
                        last = offset
                        while block := response.read(4 * 1024 * 1024):
                            f.write(block)
                            offset += len(block)
                            if offset - last >= 256 * 1024 * 1024:
                                print(f"DOWNLOAD {target.name}: {offset:,}/{size or '?'} bytes", flush=True)
                                last = offset
                break
            except (OSError, TimeoutError) as exc:
                print(f"Download attempt {attempt+1}: {exc}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(min(10, attempt + 1))
        if size is not None and part.stat().st_size != size:
            raise RuntimeError(f"Size mismatch for {target}")
        part.rename(target)
    if size is not None and target.stat().st_size != size:
        raise RuntimeError(f"Existing file has wrong size: {target}")
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {target.stat().st_size}\0".encode())
    with target.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            sha.update(block)
            git.update(block)
    digest = sha.hexdigest()
    if sha256 and digest != sha256:
        raise RuntimeError(f"SHA256 mismatch for {target}")
    if git_sha1 and git.hexdigest() != git_sha1:
        raise RuntimeError(f"Git blob hash mismatch for {target}")
    print(f"VERIFIED {target.name}: {digest}", flush=True)
    return {"path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
            "sha256": digest, "url": url}


def main(kind):
    if kind == "model":
        repo = "lerobot/pi05_libero_finetuned_v044"
        revision = "7152f13e34c6c115d808aea0e5d08aca74eac14b"
        api = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        prefix = f"https://huggingface.co/{repo}/resolve/{revision}/"
        dest = ROOT / "checkpoints/pi05-libero-v044"
        data = json.load(urllib.request.urlopen(api, timeout=30))
        files = data["siblings"]
    else:
        repo = "Sylvest/LIBERO-plus" if kind == "assets" else "lerobot/libero"
        revision = "dd2bd61b7d9a6fef1abc52d606e983b41886a149" if kind == "assets" else "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
        data = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000", timeout=30))
        assert len(data) < 1000, "Add pagination before downloading a larger repository"
        files = [{"rfilename": f["path"], "size": f["size"],
                  "lfs": {"sha256": f["lfs"]["oid"]} if "lfs" in f else {}, "blobId": f["oid"]}
                 for f in data if f["type"] == "file" and (kind == "dataset" or f["path"] == "assets.zip")]
        prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
        dest = ROOT / ("downloads/libero-plus" if kind == "assets" else "datasets/lerobot-libero")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "source-manifest.json").write_text(json.dumps({"repo": repo, "revision": revision,
                                                          "files": files}, indent=2))
    def download_item(item):
        name = item["rfilename"]
        lfs = item.get("lfs", {})
        return fetch(prefix + name, dest / name, item.get("size"), lfs.get("sha256"),
                     item.get("blobId") if not lfs else None)
    if kind == "dataset":
        with ThreadPoolExecutor(max_workers=8) as pool:
            verified = list(pool.map(download_item, files))
    else:
        verified = [download_item(item) for item in files]
    if kind == "model":
        # Public tokenizer asset used by the original OpenPI implementation.
        verified.append(fetch("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
                              dest / "paligemma_tokenizer.model",
                              sha256="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"))
    (dest / "verified-manifest.json").write_text(json.dumps({"repo": repo, "revision": revision,
                                                            "files": verified}, indent=2))
    print(f"COMPLETE {kind}: {len(verified)} verified files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["model", "assets", "dataset"])
    main(parser.parse_args().kind)
