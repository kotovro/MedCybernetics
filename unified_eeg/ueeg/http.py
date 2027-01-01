"""Small HTTP helpers with disk cache, retries and resumable-ish downloads."""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = "MedCybernetics-unified-eeg/0.1 (research data harmonization)"


def _request(url: str, timeout: float = 120.0, headers: dict | None = None) -> urllib.request.Request:
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    return urllib.request.Request(url, headers=h)


def fetch_bytes(url: str, timeout: float = 120.0, retries: int = 5) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(url, timeout), timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"GET failed: {url}: {last}")


def fetch_json(url: str, timeout: float = 120.0) -> object:
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def download_file(url: str, path: Path, expected_size: int | None = None,
                  timeout: float = 600.0, retries: int = 5) -> Path:
    """Download to a cached path, verifying Content-Length when available."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        if expected_size is None or path.stat().st_size == expected_size:
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(url, timeout), timeout=timeout) as r:
                total = r.headers.get("Content-Length")
                total = int(total) if total else expected_size
                got = 0
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
            if total is not None and got != total:
                raise IOError(f"short download {got}/{total}")
            os.replace(tmp, path)
            return path
        except Exception as exc:  # noqa: BLE001
            last = exc
            try:
                tmp.unlink()
            except OSError:
                pass
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"download failed: {url}: {last}")


def download_cached(url: str, path: Path, expected_size: int | None = None,
                    timeout: float = 600.0) -> Path:
    return download_file(url, path, expected_size, timeout=timeout)


def prefetch(jobs: list[tuple[str, Path, int | None]], workers: int = 6,
             label: str = "") -> None:
    """Download (url, path, expected_size) tuples in parallel."""
    todo = []
    for url, path, size in jobs:
        path = Path(path)
        if path.exists() and path.stat().st_size > 0 and (size is None or path.stat().st_size == size):
            continue
        todo.append((url, path, size))
    if not todo:
        return
    done = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_file, u, p, s): (u, p) for u, p, s in todo}
        for fut in concurrent.futures.as_completed(futs):
            u, p = futs[fut]
            try:
                fut.result()
                done += 1
                if done % 20 == 0 or done == len(todo):
                    mb = sum(x.stat().st_size for x in [q for _, q, _ in todo] if x.exists()) / 1e6
                    print(f"  [{label}] {done}/{len(todo)} files, {mb:.1f} MB, {time.time()-t0:.0f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  [{label}] FAILED {u}: {exc}", flush=True)
                raise


def list_s3_objects(prefix: str, bucket_url: str = "https://s3.amazonaws.com/openneuro.org") -> list[tuple[str, int]]:
    """List objects in the public OpenNeuro S3 bucket."""
    out: list[tuple[str, int]] = []
    token = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = f"{bucket_url}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        root = ET.fromstring(fetch_bytes(url, timeout=90))
        for node in root.findall("s3:Contents", ns):
            out.append((node.findtext("s3:Key", namespaces=ns) or "",
                        int(node.findtext("s3:Size", namespaces=ns) or 0)))
        if root.findtext("s3:IsTruncated", namespaces=ns) != "true":
            break
        token = root.findtext("s3:NextContinuationToken", namespaces=ns)
    return out


import urllib.parse  # noqa: E402  (used by list_s3_objects; kept at bottom to avoid confusion)
