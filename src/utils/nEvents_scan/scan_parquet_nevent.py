#!/usr/bin/env python3
"""
Scan all parquet files under each process folder defined in your Hydra config
and record their number of events into a global JSON metadata file.

Outputs:
    file_event_counts.json:
        {
            "QCD_HT50toInf": {"0001.parquet": 10000, "0002.parquet": 9850, ...},
            "ttH_incl": {"0001.parquet": 9725, ...},
            ...
        }

    python src/utils/nEvents_scan/scan_parquet_nevent.py            # as before: every file
    python src/utils/nEvents_scan/scan_parquet_nevent.py --dataset-version collide2v_v2.0 \
        --all-folders --output src/utils/nEvents_scan/file_event_counts_v2.0.json

With --dataset-version only files carrying that tag are listed, so the output is the list of good
files of that version: point $FILE_EVENT_COUNTS at it and every later stage uses those files only.
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
from omegaconf import OmegaConf
from tqdm import tqdm

VERSION_KEY = "dataset_version"


def count_events(path: str) -> tuple[str, int | str]:
    """Return the number of events in a Parquet file."""
    try:
        pf = pq.ParquetFile(path)
        return os.path.basename(path), _num_rows(pf)
    except Exception as e:
        return os.path.basename(path), f"error: {e}"


def _num_rows(pf) -> int:
    # Try standard num_rows first
    nrows = pf.metadata.num_rows
    if nrows is None:
        # Try custom metadata fallback (nEvents from your writer)
        meta = pf.metadata.metadata or {}
        if b"nEvents" in meta:
            nrows = int(meta[b"nEvents"])
        else:
            # Sum row groups if both missing (rare)
            nrows = sum(pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups))
    return nrows


def _find_key(obj, key):
    """First value stored under ``key`` anywhere in nested dicts / lists (None if absent)."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        obj = list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            found = _find_key(v, key)
            if found is not None:
                return found
    return None


def dataset_version(pf) -> str | None:
    """The ``dataset_version`` tag of an open ParquetFile (e.g. "collide2v_v2.0"), or None.

    NOT YET CHECKED AGAINST REAL v2.0 FILES (written before we had EOS access): the dataloader
    maintainer said the tag is "inside the production_final files" without saying where, so this
    looks in the three places it can be, in order:
      1. a footer key ``dataset_version``;
      2. the awkward-array record parameters in the footer key ``ak:parameters`` (the HF files keep
         ``source_root`` and ``nEvents`` there, under ``__metadata__``);
      3. a column ``dataset_version`` (first value).
    If the first scan on EOS reports every file as untagged, look at one footer and fix this
    function: it is the only place that knows where the tag is.
    """
    meta = pf.metadata.metadata or {}
    if VERSION_KEY.encode() in meta:
        return meta[VERSION_KEY.encode()].decode()
    if b"ak:parameters" in meta:
        try:
            found = _find_key(json.loads(meta[b"ak:parameters"]), VERSION_KEY)
        except ValueError:
            found = None
        if found is not None:
            return str(found)
    if VERSION_KEY in pf.schema_arrow.names and pf.metadata.num_rows:
        col = pf.read_row_group(0, columns=[VERSION_KEY]).column(0)
        if len(col):
            v = col[0].as_py()
            return None if v is None else str(v)
    return None


def scan_file(path: str) -> tuple[str, int | str, str | None]:
    """(file name, number of events or "error: ...", dataset_version tag or None)."""
    try:
        pf = pq.ParquetFile(path)
        return os.path.basename(path), _num_rows(pf), dataset_version(pf)
    except Exception as e:
        return os.path.basename(path), f"error: {e}", None


def config_folders(process_to_folder: dict) -> list[str]:
    """Dataset folders named in a process_to_folder mapping (a class may list several), in order."""
    out = []
    for value in process_to_folder.values():
        for folder in ([value] if isinstance(value, str) else list(value)):
            if folder not in out:
                out.append(str(folder))
    return out


def scan_dataset(base_dir: str, process_to_folder: dict, output_json: str, n_workers: int = 8,
                 version: str | None = None, folders: list[str] | None = None):
    """Iterate over all folders and scan parquet files in parallel.

    ``version``: keep only files whose dataset_version tag equals it (untagged files are dropped).
    The output then is the list of good files for that version; point $FILE_EVENT_COUNTS at it.
    ``folders``: scan these folders instead of the ones named in ``process_to_folder``.
    Returns {folder: Counter({tag: files})} with every tag seen (None = untagged).
    """
    summary, seen = {}, {}
    for folder_name in (folders if folders is not None else config_folders(process_to_folder)):
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.isdir(folder_path):
            print(f"⚠️  Missing folder: {folder_path}, skipping")
            continue

        files = sorted(os.path.join(folder_path, f)
                       for f in os.listdir(folder_path)
                       if f.endswith(".parquet"))
        print(f"🔍 Scanning {folder_name} ({len(files)} files)")

        class_meta, tags = {}, Counter()
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fname, nrows, tag in tqdm(ex.map(scan_file, files), total=len(files)):
                if not isinstance(nrows, int):
                    print(f"  ⚠️  {folder_name}/{fname}: {nrows}")
                    continue
                tags[tag] += 1
                if version is None or tag == version:
                    class_meta[fname] = nrows

        seen[folder_name] = tags
        summary[folder_name] = class_meta
        if version is not None:
            print(f"   kept {len(class_meta)} of {sum(tags.values())} files with {VERSION_KEY}={version!r}; "
                  f"tags seen: {dict(tags)}")

    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✅ Saved {output_json} ({len(summary)} datasets)")
    return seen


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", default="configs/data/collide2v_basic.yaml",
                    help="Hydra data config with the process_to_folder mapping")
    ap.add_argument("--base-dir", default=None, help="directory holding one folder per process "
                    "(default: base_dir of the data config, else EOS production_final)")
    ap.add_argument("--output", default="src/utils/nEvents_scan/file_event_counts.json")
    ap.add_argument("--dataset-version", default=None,
                    help='keep only files with this dataset_version tag, e.g. "collide2v_v2.0"')
    ap.add_argument("--all-folders", action="store_true",
                    help="scan every folder under the base dir, not only those in the data config")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    # --- Load your Hydra data config ---
    cfg = OmegaConf.load(a.data_config)

    # Base directory of all Parquet folders
    base_dir = a.base_dir or cfg.get("base_dir", "/eos/project/f/foundational-model-dataset/samples/production_final")

    folders = None
    if a.all_folders:
        folders = sorted(d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)))

    scan_dataset(base_dir, cfg["process_to_folder"], a.output, n_workers=a.workers,
                 version=a.dataset_version, folders=folders)
