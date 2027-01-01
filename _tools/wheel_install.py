#!/usr/bin/env python
"""Minimal wheel installer (PyPI JSON + urllib + zipfile) for a sandboxed env.

Usage: python _tools/wheel_install.py --target .deps pkg1 pkg2 ...
Resolves runtime Requires-Dist (skips extras and markers) for cp312 / win_amd64.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "wheel-install/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def pick_wheel(files, py_ver="312"):
    names = []
    for f in files:
        fn = f["filename"]
        if not fn.endswith(".whl"):
            continue
        if "win_amd64" in fn and (f"cp{py_ver}" in fn or "abi3" in fn):
            names.append(f)
        elif "none-any" in fn:
            names.append(f)
    if not names:
        return None
    # prefer cp312 over abi3 over pure-python
    names.sort(key=lambda f: (0 if f"cp{py_ver}" in f["filename"] else 1 if "abi3" in f["filename"] else 2))
    return names[0]


def req_name(spec: str) -> str:
    return re.split(r"[<>=!~;\[\s]", spec, 1)[0].strip().lower().replace("_", "-")


def resolve(pkgs, target, seen, extra_deps=()):
    todo = list(pkgs) + list(extra_deps)
    while todo:
        raw = todo.pop(0)
        name = req_name(raw)
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            meta = fetch_json(f"https://pypi.org/pypi/{name}/json")
        except Exception as e:  # noqa
            print(f"[skip] {name}: {e}")
            continue
        wheel = pick_wheel(meta["urls"])
        if wheel is None:
            print(f"[skip] {name}: no compatible wheel")
            continue
        print(f"[get] {name}=={meta['info']['version']} <- {wheel['filename']}")
        dest = target / wheel["filename"]
        expected = wheel.get("size", 0)
        for attempt in range(5):
            req = urllib.request.Request(wheel["url"], headers={"User-Agent": "wheel-install/0.1"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                if expected and dest.stat().st_size != expected:
                    print(f"  [retry {attempt}] size {dest.stat().st_size} != {expected}")
                    continue
                break
            except Exception as e:  # noqa
                print(f"  [retry {attempt}] {e}")
        else:
            print(f"[fail] {name}: could not download")
            continue
        with zipfile.ZipFile(dest) as z:
            z.extractall(target)
            meta_files = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
            if meta_files:
                txt = z.read(meta_files[0]).decode("utf-8", "replace")
                for line in txt.splitlines():
                    if line.startswith("Requires-Dist:"):
                        spec = line.split(":", 1)[1].strip()
                        if "extra ==" in spec:
                            continue
                        dep = req_name(spec)
                        if dep not in seen:
                            todo.append(dep)
        dest.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=".deps")
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("pkgs", nargs="+")
    a = ap.parse_args()
    target = Path(a.target).resolve()
    target.mkdir(parents=True, exist_ok=True)
    resolve(a.pkgs, target, set(), a.extra)


if __name__ == "__main__":
    main()
