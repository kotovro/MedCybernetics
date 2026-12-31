#!/usr/bin/env python
"""Download the EEG portion of OpenNeuro ds007262 v1.1.0.

The dataset is public in the OpenNeuro S3 bucket.  This script deliberately
downloads only the BIDS metadata and ``sub-*/eeg`` files.  The dataset's
ECG, pupil and ``sourcedata/xdf`` trees are not needed for the EEG-only
RandomForest experiments in this subproject.

Examples
--------
python download_dataset.py --out data/ds007262
python download_dataset.py --out data/ds007262 --all
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests

S3_BASE = "https://s3.amazonaws.com/openneuro.org"
DATASET_ID = "ds007262"
DATASET_VERSION = "1.1.0"

ROOT_NAMES = {
    "README.md",
    "CHANGES",
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "task-arithmetic_events.json",
    "task-arithmetic_eeg.json",
    "datacite.yml",
    ".bidsignore",
    ".gitattributes",
}

_thread_local = threading.local()


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int


def _session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": "ds007262-eeg-rf/0.1"})
        _thread_local.session = session
    return session


def list_objects(prefix: str) -> list[ObjectInfo]:
    """List all S3 objects below ``prefix`` using ListObjectsV2."""
    out: list[ObjectInfo] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        response = _session().get(S3_BASE, params=params, timeout=120)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for node in root.findall("s3:Contents", ns):
            out.append(
                ObjectInfo(
                    key=node.findtext("s3:Key", namespaces=ns) or "",
                    size=int(node.findtext("s3:Size", namespaces=ns) or 0),
                )
            )
        token = root.findtext("s3:NextContinuationToken", namespaces=ns)
        if not token:
            break
    return [item for item in out if item.key]


def select_files(objects: Iterable[ObjectInfo], include_all: bool) -> list[ObjectInfo]:
    prefix = f"{DATASET_ID}/"
    selected: list[ObjectInfo] = []
    for obj in objects:
        if not obj.key.startswith(prefix):
            continue
        rel = obj.key[len(prefix) :]
        if include_all:
            selected.append(obj)
            continue
        parts = rel.split("/")
        if len(parts) == 1 and parts[0] in ROOT_NAMES:
            selected.append(obj)
        elif len(parts) >= 3 and parts[0].startswith("sub-") and parts[1] == "eeg":
            selected.append(obj)
    return selected


def _local_path(out_root: Path, key: str) -> Path:
    prefix = f"{DATASET_ID}/"
    rel = key[len(prefix) :] if key.startswith(prefix) else key
    return out_root / rel


def _download_one(item: ObjectInfo, out_root: Path, retries: int = 4) -> tuple[str, str]:
    target = _local_path(out_root, item.key)
    if target.exists() and target.stat().st_size == item.size:
        return item.key, "skip"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    url = f"{S3_BASE}/{item.key}"
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with _session().get(url, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            if tmp.stat().st_size != item.size:
                raise IOError(
                    f"short download: got {tmp.stat().st_size} bytes, expected {item.size}"
                )
            os.replace(tmp, target)
            return item.key, "downloaded"
        except Exception as exc:  # noqa: BLE001 - retried below and re-raised
            last_error = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"failed to download {item.key}: {last_error}")


def download(objects: list[ObjectInfo], out_root: Path, workers: int) -> dict[str, int]:
    out_root.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "skip": 0, "failed": 0}
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, obj, out_root): obj for obj in objects}
        for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            obj = futures[future]
            try:
                key, status = future.result()
                counts[status] += 1
            except Exception as exc:  # noqa: BLE001
                counts["failed"] += 1
                failures.append(f"{obj.key}: {exc}")
            if idx % 20 == 0 or idx == len(futures):
                print(f"[{idx}/{len(futures)}] downloaded={counts['downloaded']} "
                      f"skipped={counts['skip']} failed={counts['failed']}")
    if failures:
        sys.stderr.write("\n".join(failures) + "\n")
    return counts


def verify_version(out_root: Path) -> None:
    description = out_root / "dataset_description.json"
    if not description.exists():
        print("Warning: dataset_description.json is missing")
        return
    text = description.read_text(encoding="utf-8", errors="replace")
    expected = f"ds007262.v{DATASET_VERSION}"
    if expected not in text:
        print(f"Warning: dataset_description.json does not mention {expected}")
    else:
        print(f"Verified DOI/version marker: {expected}")
    participants = out_root / "participants.tsv"
    if participants.exists():
        rows = participants.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        print(f"participants.tsv rows (including header): {len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="data/ds007262",
        help="Destination BIDS root (default: data/ds007262)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download every object (ECG, pupil, XDF too), not only EEG and root metadata.",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out_root = Path(args.out).resolve()
    print(f"Listing objects in {DATASET_ID} ...")
    objects = list_objects(f"{DATASET_ID}/")
    selected = select_files(objects, include_all=args.all)
    total_mb = sum(item.size for item in selected) / 1024 / 1024
    print(f"Selected {len(selected)} objects ({total_mb:.1f} MiB) from {len(objects)} dataset objects")
    counts = download(selected, out_root, workers=max(1, args.workers))
    print(f"Done: {counts}; output={out_root}")
    verify_version(out_root)
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
