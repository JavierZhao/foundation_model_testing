#!/usr/bin/env python3
"""Write a file_event_counts JSON for Hugging Face collide-1m (exact counts from parquet footers).

    python scripts/hf_event_counts.py --out src/utils/nEvents_scan/hf_collide1m_file_event_counts.json

Point the pipeline at it with FILE_EVENT_COUNTS=<that path> (see src/data/utils.py:event_counts_path).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.hf_source import build_event_counts, list_top_folders  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folders", nargs="*", help="process folders (default: all in the repo)")
    ap.add_argument("--max-files-per-folder", type=int, default=None)
    a = ap.parse_args()
    folders = a.folders or list_top_folders()
    counts = build_event_counts(folders, a.max_files_per_folder)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(counts, f, indent=1, sort_keys=True)
    n = sum(len(v) for v in counts.values())
    print(f"wrote {a.out}: {len(counts)} folders, {n} files, {sum(sum(v.values()) for v in counts.values())} events")


if __name__ == "__main__":
    main()
