"""Minimal Zarr v3 reader for NEMAR ``biosigio`` stores.

NEMAR publishes every recording as a Zarr v3 array in a public S3 bucket
(``https://nemar.s3.us-east-2.amazonaws.com/<dataset>/zarr/``).  The arrays
use the ``sharding_indexed`` codec with little-endian int16 payloads
compressed by Blosc/zstd.  This module reads only metadata plus the requested
shards and caches shards on disk, so it does not need the ``zarr`` package.

Layout (see <dataset>/zarr/index.json):
    <zarr_rel>/<group>/zarr.json        group attributes + channels
    <zarr_rel>/<group>/0/zarr.json      array shape / codecs / scale+offset
    <zarr_rel>/<group>/0/c/<chunk>/<j>  shard files
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numcodecs
import numpy as np

from .config import CACHE
from .http import download_file, fetch_json

NEMAR_S3 = "https://nemar.s3.us-east-2.amazonaws.com"


class ZarrError(RuntimeError):
    pass


class NEMARZarrStore:
    def __init__(self, dataset_id: str, zarr_rel: str, group: str | None = None,
                 cache_root: Path | None = None):
        self.dataset_id = dataset_id
        self.zarr_rel = zarr_rel.strip("/")
        self.group = group
        self.cache_root = Path(cache_root or CACHE)
        self.base = f"{NEMAR_S3}/{dataset_id}/zarr/{self.zarr_rel}"
        self._meta = None
        self._array = None
        self.channels: list[str] = []
        self.rate: float = 0.0
        self.n_samples: int = 0

    # ---- metadata ---------------------------------------------------------
    def _json(self, rel: str) -> dict:
        path = self.cache_root / self.dataset_id / "zarr" / self.zarr_rel / rel
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        data = fetch_json(f"{self.base}/{rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return data

    def prepare(self) -> "NEMARZarrStore":
        if self._meta is not None:
            return self
        if self.group is None:
            # Find the signal group by probing the level-0 array metadata.
            index = fetch_json(f"{NEMAR_S3}/{self.dataset_id}/zarr/index.json")
            for s in index["stores"]:
                if s["zarr"].strip("/") == self.zarr_rel:
                    self.group = s["groups"][0]["name"]
                    break
        if self.group is None:
            raise ZarrError(f"no group for {self.zarr_rel}")
        meta = self._json(f"{self.group}/zarr.json")
        attrs = meta["attributes"]
        self._meta = attrs
        self.channels = [c["label"] for c in sorted(attrs["channels"], key=lambda c: c.get("row_index", 0))]
        self.rate = float(attrs["rate"])
        self.n_samples = int(attrs["n_samples"])
        self._array = self._json(f"{self.group}/0/zarr.json")
        return self

    # ---- shard jobs -------------------------------------------------------
    def _chunk_shape(self) -> tuple[int, int]:
        cfg = self._array["chunk_grid"]["configuration"]
        return int(cfg["chunk_shape"][0]), int(cfg["chunk_shape"][1])

    def shard_jobs(self, max_shards: int | None = None) -> list[tuple[str, Path, int | None]]:
        self.prepare()
        shard = self._chunk_shape()
        n_ch = int(self._array["shape"][0])
        n_samp = int(self._array["shape"][1])
        n_chunks_t = math.ceil(n_samp / shard[1])
        if max_shards is not None:
            n_chunks_t = min(n_chunks_t, int(max_shards))
        jobs = []
        for j in range(n_chunks_t):
            rel = f"{self.group}/0/c/0/{j}"
            path = self.cache_root / self.dataset_id / "zarr" / self.zarr_rel / rel
            jobs.append((f"{self.base}/{rel}", path, None))
        return jobs

    # ---- decode -----------------------------------------------------------
    @staticmethod
    def _decode_blob(blob: bytes, config: dict) -> bytes:
        shuffle = numcodecs.Blosc.SHUFFLE if config.get("shuffle") == "shuffle" else numcodecs.Blosc.NOSHUFFLE
        codec = numcodecs.Blosc(
            cname=config.get("cname", "zstd"),
            clevel=int(config.get("clevel", 5)),
            shuffle=shuffle,
            blocksize=int(config.get("blocksize", 0)),
        )
        return codec.decode(blob)

    def read(self, max_shards: int | None = None) -> tuple[list[str], float, np.ndarray]:
        self.prepare()
        arr = self._array
        shape = (int(arr["shape"][0]), int(arr["shape"][1]))
        n_ch, n_samp = shape
        outer = arr["codecs"][0]
        if outer["name"] != "sharding_indexed":
            raise ZarrError(f"unsupported outer codec {outer['name']}")
        ocfg = outer["configuration"]
        inner_shape = tuple(int(x) for x in ocfg["chunk_shape"])
        inner_codecs = ocfg["codecs"]
        shard_shape = self._chunk_shape()
        n_t = math.ceil(n_samp / shard_shape[1])
        if max_shards is not None:
            n_t = min(n_t, int(max_shards))
        n_c_t = math.ceil(shard_shape[1] / inner_shape[1])
        n_c_c = math.ceil(shard_shape[0] / inner_shape[0])
        entries = n_c_c * n_c_t
        index_bytes = entries * 16

        out = np.zeros((n_ch, n_samp), dtype=np.float32)
        for j in range(n_t):
            rel = f"{self.group}/0/c/0/{j}"
            path = self.cache_root / self.dataset_id / "zarr" / self.zarr_rel / rel
            if not path.exists():
                download_file(f"{self.base}/{rel}", path)
            blob = path.read_bytes()
            if len(blob) < index_bytes + 4:
                continue
            index = blob[-4 - index_bytes:-4]
            pairs = [struct.unpack_from("<QQ", index, i * 16) for i in range(entries)]
            shard_t0 = j * shard_shape[1]
            for k, (offset, nbytes) in enumerate(pairs):
                if nbytes == 0 or offset == 0xFFFFFFFFFFFFFFFF:
                    continue
                ic = k // n_c_t
                it = k % n_c_t
                data = blob[offset:offset + nbytes]
                for codec in reversed(inner_codecs):
                    name = codec["name"]
                    if name == "blosc":
                        data = self._decode_blob(data, codec.get("configuration", {}))
                    elif name == "bytes":
                        continue
                    elif name == "gzip":
                        import gzip
                        data = gzip.decompress(data)
                    else:
                        raise ZarrError(f"unsupported inner codec {name}")
                dtype = arr["data_type"]
                np_dtype = np.dtype("<i2") if dtype == "int16" else np.dtype("<f4") if dtype == "float32" else None
                if np_dtype is None:
                    raise ZarrError(f"unsupported dtype {dtype}")
                chunk = np.frombuffer(data, dtype=np_dtype).reshape(inner_shape[0], inner_shape[1]).astype(np.float32)
                # Place the inner chunk, clipping at the array boundary.
                ch0 = ic * inner_shape[0]
                t0 = shard_t0 + it * inner_shape[1]
                ch1 = min(ch0 + inner_shape[0], n_ch)
                t1 = min(t0 + inner_shape[1], n_samp)
                if ch1 > ch0 and t1 > t0:
                    out[ch0:ch1, t0:t1] = chunk[:ch1 - ch0, :t1 - t0]

        attrs = arr.get("attributes", {})
        scale = attrs.get("scale")
        offset = attrs.get("offset")
        if scale is not None:
            out = out * np.asarray(scale, dtype=np.float32)[:, None]
        if offset is not None:
            out = out + np.asarray(offset, dtype=np.float32)[:, None]
        return self.channels, self.rate, out
