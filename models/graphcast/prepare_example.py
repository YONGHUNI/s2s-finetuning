"""Cache the official operational checkpoint, statistics and one HRES example."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
from urllib.parse import quote, urlencode
from urllib.request import urlopen

BUCKET = "dm_graphcast"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
PREFIX = "graphcast/"
CHECKPOINT = ("GraphCast_operational - ERA5-HRES 1979-2021 - resolution 0.25"
              " - pressure levels 13 - mesh 2to6 - precipitation output only.npz")
STATS = ("diffs_stddev_by_level.nc", "mean_by_level.nc", "stddev_by_level.nc")


def objects(prefix):
    page = None
    while True:
        query = {"prefix": prefix, "fields": "nextPageToken,items(name,size,md5Hash,generation)"}
        if page:
            query["pageToken"] = page
        with urlopen(f"{API}?{urlencode(query)}", timeout=60) as response:
            result = json.load(response)
        yield from result.get("items", [])
        page = result.get("nextPageToken")
        if not page:
            break


def exact(name):
    return next(item for item in objects(name) if item["name"] == name)


def choose_dataset(items):
    candidates = []
    for item in items:
        name = Path(item["name"]).name
        if not name.endswith(".nc"):
            continue
        parts = dict(part.split("-", 1) for part in name[:-3].split("_") if "-" in part)
        try:
            steps = int(parts["steps"])
            matching = (parts.get("source") == "hres" and
                        float(parts["res"]) == 0.25 and int(parts["levels"]) == 13)
        except (KeyError, ValueError):
            continue
        if matching and steps >= 1:
            candidates.append((int(item["size"]), item["name"], item))
    if not candidates:
        raise RuntimeError("No matching 0.25-degree, 13-level HRES example in the official bucket.")
    return min(candidates, key=lambda candidate: candidate[:2])[2]


def digests(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
    return sha.hexdigest(), base64.b64encode(md5.digest()).decode()


def fetch(item, cache):
    name = item["name"]
    path = cache / name
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = item.get("md5Hash")
    if not expected:
        raise RuntimeError(f"Missing GCS MD5 for {name}; refusing unverified download.")
    if path.is_file() and path.stat().st_size == int(item["size"]):
        sha, md5 = digests(path)
        if md5 == expected:
            return record(item, path, sha)
    temporary = path.with_suffix(path.suffix + ".partial")
    query = urlencode({"alt": "media", "generation": item["generation"]})
    url = f"https://storage.googleapis.com/download/storage/v1/b/{BUCKET}/o/{quote(name, safe='')}?{query}"
    print(f"Downloading {name} ({int(item['size']):,} bytes)", flush=True)
    try:
        with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
        sha, md5 = digests(temporary)
        if temporary.stat().st_size != int(item["size"]) or md5 != expected:
            raise RuntimeError(f"Download integrity check failed: {name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return record(item, path, sha)


def record(item, path, sha):
    return {
        "uri": f"gs://{BUCKET}/{item['name']}",
        "generation": item["generation"],
        "sha256": sha,
        "path": str(path.resolve()),
        "size_bytes": int(item["size"]),
    }


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Prepare example data within a Slurm allocation.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = exact(PREFIX + "params/" + CHECKPOINT)
    dataset = choose_dataset(objects(PREFIX + "dataset/"))
    manifest = {
        "purpose": "engineering_check_not_scientific_training",
        "source": "official_hres_example",
        "checkpoint": fetch(checkpoint, args.cache),
        "dataset": fetch(dataset, args.cache),
        "statistics": {name: fetch(exact(PREFIX + "stats/" + name), args.cache)
                       for name in STATS},
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Input manifest: {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
