"""Hugging Face `collide-1m` as a raw-parquet source (public, no login needed).

Used by the NRP pilot while CERN EOS access is pending:
- list the parquet shards of a process folder;
- read the exact event count of a shard from its parquet footer (two HTTP range requests,
  no full download), to build a file_event_counts JSON;
- download shards into ``<dataset_dir>/<folder>/`` atomically, skipping complete ones.

Only the standard library and pyarrow are used, so this runs in the job image as is.

Caveat (plan §10): collide-1m is not identical to EOS ``production_final``. It lacks some
high-level columns and stores particle PIDs as int8. Use the ``hf_pilot_*`` experiment configs.
"""

from __future__ import annotations

import io
import json
import os
import struct
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pyarrow.parquet as pq

HF_REPO = "fastmachinelearning/collide-1m"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
USER_AGENT = "collide2v-pipeline/1.0"


def _url(path: str, repo: str = HF_REPO, revision: str = "main") -> str:
    return f"{HF_ENDPOINT}/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def _open(url: str, headers: Optional[dict] = None, timeout: float = 120.0, retries: int = 4):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception:  # network hiccups and HF rate limits: back off and retry
            if attempt == retries - 1:
                raise
            time.sleep(5 * 2**attempt)


def list_folder(folder: str, repo: str = HF_REPO, revision: str = "main") -> Dict[str, int]:
    """{file name: size in bytes} for the parquet shards directly under ``folder``."""
    url = f"{HF_ENDPOINT}/api/datasets/{repo}/tree/{revision}/{urllib.parse.quote(folder)}"
    with _open(url) as r:
        items = json.load(r)
    return {
        Path(it["path"]).name: int(it.get("size", 0))
        for it in items
        if it.get("type") == "file" and it["path"].endswith(".parquet")
    }


def list_top_folders(repo: str = HF_REPO, revision: str = "main") -> List[str]:
    url = f"{HF_ENDPOINT}/api/datasets/{repo}/tree/{revision}"
    with _open(url) as r:
        return sorted(it["path"] for it in json.load(r) if it.get("type") == "directory")


def remote_num_rows(folder: str, fname: str, repo: str = HF_REPO, revision: str = "main") -> int:
    """Exact number of events in a remote shard, read from the parquet footer only."""
    url = _url(f"{folder}/{fname}", repo, revision)
    with _open(url, {"Range": "bytes=-8"}) as r:
        tail = r.read()
    if len(tail) != 8 or tail[4:] != b"PAR1":
        raise ValueError(f"{folder}/{fname}: not a parquet file (or Range unsupported)")
    footer_len = struct.unpack("<I", tail[:4])[0]
    with _open(url, {"Range": f"bytes=-{footer_len + 8}"}) as r:
        blob = r.read()
    return int(pq.read_metadata(io.BytesIO(blob)).num_rows)


def download(folder: str, fname: str, dest_root: str | Path, expected_size: Optional[int] = None,
             repo: str = HF_REPO, revision: str = "main", chunk: int = 8 << 20) -> Path:
    """Download one shard to ``dest_root/folder/fname`` (atomic rename; skip if complete)."""
    dest = Path(dest_root) / folder / fname
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{fname}.{os.getpid()}.part")
    try:
        with _open(_url(f"{folder}/{fname}", repo, revision), timeout=600) as r, open(part, "wb") as f:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
        if expected_size is not None and part.stat().st_size != expected_size:
            raise IOError(f"{folder}/{fname}: got {part.stat().st_size} bytes, expected {expected_size}")
        pq.read_metadata(part)  # fail now on a truncated file, not later in the vectorizer
        os.replace(part, dest)
    finally:
        if part.exists():
            part.unlink()
    return dest


def stage_manifest(manifest: Dict[str, Dict[str, List[str]]], dest_root: str | Path,
                   sizes: Optional[Dict[str, Dict[str, int]]] = None) -> List[Path]:
    """Download every file a split manifest ({folder: {split: [files]}}) names."""
    out = []
    for folder, splits in manifest.items():
        for files in splits.values():
            for fname in files:
                size = (sizes or {}).get(folder, {}).get(fname)
                out.append(download(folder, fname, dest_root, expected_size=size))
    return out


def build_event_counts(folders: Iterable[str], max_files_per_folder: Optional[int] = None,
                       log=print) -> Dict[str, Dict[str, int]]:
    """{folder: {file: n_events}} in the format of src/utils/nEvents_scan/file_event_counts.json."""
    counts: Dict[str, Dict[str, int]] = {}
    for folder in folders:
        files = sorted(list_folder(folder))
        if max_files_per_folder:
            files = files[:max_files_per_folder]
        counts[folder] = {f: remote_num_rows(folder, f) for f in files}
        log(f"{folder}: {len(files)} files, {sum(counts[folder].values())} events")
    return counts
