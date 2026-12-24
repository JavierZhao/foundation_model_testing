#!/usr/bin/env python3
"""One shard of a pipeline stage, run inside a Kubernetes Indexed Job pod (NRP Nautilus).

    python scripts/k8s_task.py vectorize  [--index I] [--num-chunks N] [--source hf] -- <hydra overrides>
    python scripts/k8s_task.py preprocess [--index I] [--num-chunks N]               -- <hydra overrides>

This is the in-cluster replacement for scripts/submit_*_jobs.py + condor: every pod composes
the same Hydra config, rebuilds the same deterministic file list (sorted; split manifest with
seed 42, as the condor submitter does), and processes the entries with ``position % N == I``.
``I`` defaults to $JOB_COMPLETION_INDEX (set by Kubernetes) and ``N`` to $NUM_CHUNKS.
Finished outputs are skipped, so a retried or re-submitted Job only redoes missing files.

vectorize:  optionally download the pod's raw shards (``--source hf``), then run
            src/data/vectorize_job.py on them. Fails if any expected output is missing
            (the vectorizer itself logs read errors and exits 0).
preprocess: pod 0 fits the normalization if norm_stats.json is missing and then writes a
            ``norm_stats.done`` marker; the other pods wait for the marker. Then each pod runs
            src/preprocessing/preprocess_job.py on its share of the vectorized files.

Render the Job manifests with scripts/k8s_jobs.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

Entry = Tuple[str, str, str]  # (folder, split, file name); vectorize entries of a class made of
# several dataset folders are "dataset folder/file[:row cap]" (src/data/class_folders.py)
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- helpers

def compose(overrides: Sequence[str]):
    from hydra import compose as hcompose, initialize_config_dir

    with initialize_config_dir(version_base="1.3", config_dir=str(REPO / "configs")):
        return hcompose("vectorize_preprocess.yaml", overrides=list(overrides))


def my_share(entries: Sequence, index: int, num_chunks: int) -> list:
    """Entries at positions index, index+N, ... (round-robin spreads classes over pods)."""
    if not 0 <= index < num_chunks:
        raise ValueError(f"index {index} outside 0..{num_chunks - 1}")
    return list(entries[index::num_chunks])


def to_manifest(entries: Sequence[Entry]) -> Dict[str, Dict[str, List[str]]]:
    out: Dict[str, Dict[str, List[str]]] = {}
    for folder, split, fname in entries:
        out.setdefault(folder, {s: [] for s in SPLITS})[split].append(fname)
    return out


def run_job(script: str, manifest: dict, overrides: Sequence[str]) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(manifest, f)
        mpath = f.name
    cmd = [sys.executable, str(REPO / script), "--manifest-path", mpath, *overrides,
           f"hydra.run.dir={tempfile.mkdtemp(prefix='hydra_')}"]
    print("▶", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def missing_outputs(out_root: Path, entries: Sequence[Entry], suffix_from: str) -> List[Path]:
    from src.data.class_folders import parse_entry

    paths = [out_root / split / folder / parse_entry(fname)[1].replace(suffix_from, "_x.npy")
             for folder, split, fname in entries]
    return [p for p in paths if not p.exists()]


def vectorize_entries(cfg) -> Tuple[List[Entry], dict]:
    """All (folder, split, parquet) of the deterministic split manifest, sorted, and the manifest."""
    from src.data.class_folders import class_folders
    from src.data.utils import load_global_filelist, make_split_manifest

    data = cfg.data
    folder_map, sources = class_folders(data.process_to_folder, data.to_classify)
    folders = [folder_map[c] for c in data.to_classify]
    manifest = make_split_manifest(load_global_filelist(), list(data.train_val_test_split_per_class),
                                   folders, seed=42, sources=sources, bin_weights=data.get("bin_weights"))
    missing = [f for f in folders if not any(manifest.get(f, {}).values())]
    if missing:
        raise RuntimeError(f"No files for {missing} in the event-count list (FILE_EVENT_COUNTS?)")
    return sorted((folder, split, fn) for folder, splits in manifest.items()
                  for split, files in splits.items() for fn in files), manifest


def preprocess_entries(cfg) -> List[Entry]:
    from src.data.class_folders import class_folders

    vec = Path(cfg.data.paths.eos_vec_dir)
    folder_map, _ = class_folders(cfg.data.process_to_folder, cfg.data.to_classify)
    out = []
    for c in cfg.data.to_classify:
        folder = folder_map[c]
        for split in SPLITS:
            out += [(folder, split, p.name) for p in (vec / split / folder).glob("*_x.npy")]
    return sorted(out)


# ----------------------------------------------------------------------------- stages

def stage_vectorize(cfg, overrides, index, num_chunks, source) -> None:
    entries, manifest = vectorize_entries(cfg)
    vec_dir = Path(cfg.data.paths.eos_vec_dir)
    if index == 0:
        vec_dir.mkdir(parents=True, exist_ok=True)
        (vec_dir / "split_manifest_global.json").write_text(json.dumps(manifest, indent=2))
    mine = my_share(entries, index, num_chunks)
    todo = [e for e in mine if missing_outputs(vec_dir, [e], ".parquet")]
    print(f"🟢 pod {index}/{num_chunks}: {len(mine)} files, {len(todo)} to vectorize", flush=True)
    if not todo:
        return
    if source == "hf":
        from src.data.class_folders import entry_source
        from src.data.hf_source import list_folder, stage_manifest

        # download from the dataset folder each entry is read from (not the class's output folder)
        raw = [(*entry_source(folder, fname), split) for folder, split, fname in todo]
        sizes = {f: list_folder(f) for f in {src for src, _, _ in raw}}
        t0 = time.time()
        stage_manifest(to_manifest([(src, split, fn) for src, fn, split in raw]), cfg.data.paths.dataset_dir, sizes)
        print(f"🟢 staged {len(todo)} shards from HF in {time.time() - t0:.0f} s", flush=True)
    run_job("src/data/vectorize_job.py", to_manifest(todo), overrides)
    bad = missing_outputs(vec_dir, todo, ".parquet")
    if bad:
        raise SystemExit(f"❌ {len(bad)} vectorized outputs missing, e.g. {bad[:3]} (see ❌ lines above)")
    print(f"✅ pod {index}: vectorized {len(todo)} files", flush=True)


def stage_preprocess(cfg, overrides, index, num_chunks, wait_s: int = 6 * 3600) -> None:
    from omegaconf import OmegaConf

    pre_dir = Path(cfg.data.paths.eos_preproc_dir)
    stats, done = pre_dir / "norm_stats.json", pre_dir / "norm_stats.done"
    if index == 0 and not done.exists():
        if not stats.exists():
            from src.data.class_folders import class_folders
            from src.preprocessing.preprocess import PreprocessingPipeline

            pre = OmegaConf.to_container(cfg.preprocess, resolve=True)
            pre.update(mode="fit_only", enabled=True)
            paths = {k: cfg.data.paths[k] for k in ("eos_vec_dir", "tmp_preproc_dir", "eos_preproc_dir")}
            PreprocessingPipeline(paths=paths, preprocess_cfg=OmegaConf.create(pre),
                                  process_to_folder=class_folders(cfg.data.process_to_folder,
                                                                  cfg.data.to_classify)[0],
                                  class_order=list(cfg.data.to_classify), device="cpu").run()
        if not stats.exists():
            raise SystemExit(f"❌ fit_only did not write {stats}")
        done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    t0 = time.time()
    while not done.exists():
        if time.time() - t0 > wait_s:
            raise SystemExit(f"❌ timed out waiting for {done} (pod 0 fits the normalization)")
        time.sleep(30)

    entries = preprocess_entries(cfg)
    mine = my_share(entries, index, num_chunks)
    todo = [e for e in mine if missing_outputs(pre_dir, [e], "_x.npy")]
    print(f"🟢 pod {index}/{num_chunks}: {len(mine)} files, {len(todo)} to preprocess", flush=True)
    if not todo:
        return
    run_job("src/preprocessing/preprocess_job.py", to_manifest(todo), overrides)
    bad = missing_outputs(pre_dir, todo, "_x.npy")
    if bad:
        raise SystemExit(f"❌ {len(bad)} preprocessed outputs missing, e.g. {bad[:3]}")
    print(f"✅ pod {index}: preprocessed {len(todo)} files", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["vectorize", "preprocess"])
    ap.add_argument("--index", type=int, default=int(os.environ.get("JOB_COMPLETION_INDEX", 0)))
    ap.add_argument("--num-chunks", type=int, default=int(os.environ.get("NUM_CHUNKS", 1)))
    ap.add_argument("--source", choices=["none", "hf"], default="none",
                    help="download missing raw shards first (vectorize only)")
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    a.overrides = argv[cut + 1:]  # Hydra overrides, after --
    cfg = compose([o for o in a.overrides if not o.startswith("hydra.")])
    print(f"🟢 {a.stage}: label={cfg.data.label} pod {a.index}/{a.num_chunks}", flush=True)
    if a.stage == "vectorize":
        stage_vectorize(cfg, a.overrides, a.index, a.num_chunks, a.source)
    else:
        stage_preprocess(cfg, a.overrides, a.index, a.num_chunks)


if __name__ == "__main__":
    main()
