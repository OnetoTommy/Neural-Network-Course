"""Download LibriSpeech, build manifests, and create the fixed 10-hour training subset.

Usage:
    python -m src.prepare_data                       # download + manifests
    python -m src.prepare_data --mirror us           # use a mirror if openslr.org is slow
    python -m src.prepare_data --skip-download       # data already extracted under <root>/LibriSpeech

Outputs (under <data root>/manifests/):
    train-clean-100.csv, dev-clean.csv, test-clean.csv   full split manifests
    train_10h.csv                                        the fixed random training subset
Each manifest row: id, path (relative to the data root), duration (seconds), text.
"""
import argparse
import csv
import os
import random
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf
from tqdm import tqdm

from .config import load_config

MIRRORS = {
    "openslr": "https://www.openslr.org/resources/12",
    "us": "https://us.openslr.org/resources/12",
    "eu": "https://openslr.elda.org/resources/12",
    "cn": "https://openslr.magicdatatech.com/resources/12",
}
FIELDS = ["id", "path", "duration", "text"]


def train_manifest_name(cfg: dict) -> str:
    hours = cfg["data"]["train_hours"]
    hours = int(hours) if float(hours).is_integer() else hours
    return f"train_{hours}h"


def manifest_path(data_root: str, name: str) -> str:
    return os.path.join(data_root, "manifests", f"{name}.csv")


def read_manifest(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["duration"] = float(r["duration"])
    return rows


def write_manifest(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})


def _download(url: str, dest: str) -> None:
    tmp = dest + ".part"
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=os.path.basename(dest)) as bar:
        def hook(blocks, block_size, total):
            if total > 0:
                bar.total = total
            bar.update(blocks * block_size - bar.n)
        urllib.request.urlretrieve(url, tmp, reporthook=hook)
    os.replace(tmp, dest)


def _extract(archive: str, root: str) -> None:
    print(f"Extracting {os.path.basename(archive)} ...")
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(root, filter="data")
        except TypeError:  # Python without tarfile filters
            tar.extractall(root)


def ensure_subset(root: str, subset: str, mirror: str, keep_archive: bool) -> str:
    subset_dir = os.path.join(root, "LibriSpeech", subset)
    if os.path.isdir(subset_dir) and os.listdir(subset_dir):
        print(f"[skip] {subset} already extracted at {subset_dir}")
        return subset_dir
    os.makedirs(root, exist_ok=True)
    archive = os.path.join(root, f"{subset}.tar.gz")
    if not os.path.exists(archive):
        url = f"{MIRRORS[mirror]}/{subset}.tar.gz"
        print(f"Downloading {url}")
        _download(url, archive)
    _extract(archive, root)
    if not keep_archive:
        os.remove(archive)
    return subset_dir


def scan_subset(root: str, subset: str, workers: int = 16) -> list:
    subset_dir = os.path.join(root, "LibriSpeech", subset)
    if not os.path.isdir(subset_dir):
        raise FileNotFoundError(f"{subset_dir} not found. Run without --skip-download, or check --data-root.")
    rows = []
    for dirpath, _, files in os.walk(subset_dir):
        for name in files:
            if not name.endswith(".trans.txt"):
                continue
            with open(os.path.join(dirpath, name), encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    utt_id, text = line.split(" ", 1)
                    audio = os.path.join(dirpath, f"{utt_id}.flac")
                    if os.path.exists(audio):
                        rows.append({"id": utt_id, "abs": audio, "path": os.path.relpath(audio, root), "text": text})

    def duration(r):
        return sf.info(r["abs"]).duration

    with ThreadPoolExecutor(max_workers=workers) as pool:
        durs = list(tqdm(pool.map(duration, rows), total=len(rows), desc=f"Reading {subset} durations"))
    for r, d in zip(rows, durs):
        r["duration"] = round(d, 3)
    rows.sort(key=lambda r: r["id"])
    return rows


def make_train_subset(rows: list, hours: float, max_duration: float, seed: int) -> list:
    """Shuffle with a fixed seed and keep clips until the total reaches `hours`."""
    candidates = [r for r in rows if r["duration"] <= max_duration]
    random.Random(seed).shuffle(candidates)
    target, total, chosen = hours * 3600.0, 0.0, []
    for r in candidates:
        if total >= target:
            break
        chosen.append(r)
        total += r["duration"]
    chosen.sort(key=lambda r: r["id"])
    return chosen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data-root", help="override data.root from the config")
    p.add_argument("--mirror", choices=sorted(MIRRORS), default="openslr")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--keep-archives", action="store_true", help="keep the .tar.gz files after extracting")
    p.add_argument("--force", action="store_true", help="rebuild manifests that already exist")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    root = args.data_root or cfg["data"]["root"]
    d = cfg["data"]
    splits = [d["train_subset"], d["valid_subset"], d["test_subset"]]

    manifests = {}
    for subset in splits:
        if not args.skip_download:
            ensure_subset(root, subset, args.mirror, args.keep_archives)
        path = manifest_path(root, subset)
        if os.path.exists(path) and not args.force:
            print(f"[skip] manifest exists: {path}")
            manifests[subset] = read_manifest(path)
        else:
            manifests[subset] = scan_subset(root, subset, args.workers)
            write_manifest(path, manifests[subset])
            print(f"Wrote {path}")

    train_rows = make_train_subset(manifests[d["train_subset"]], d["train_hours"], d["max_duration"], d["seed"])
    train_path = manifest_path(root, train_manifest_name(cfg))
    write_manifest(train_path, train_rows)
    print(f"Wrote {train_path}")

    print("\nSummary")
    for name, rows in [(train_manifest_name(cfg), train_rows)] + [(s, manifests[s]) for s in splits[1:]]:
        hours = sum(r["duration"] for r in rows) / 3600
        print(f"  {name:<16} {len(rows):>6} utterances  {hours:6.2f} h")


if __name__ == "__main__":
    main()
