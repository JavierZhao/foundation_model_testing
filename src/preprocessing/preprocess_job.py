import argparse
import json
import hydra
import sys
import os
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.class_folders import class_folders
from src.preprocessing.preprocess import PreprocessingPipeline
from src.utils.job_args import split_job_argv, check_manifest_folders

"""
Preprocess job script for applying preprocessing to data based on a given manifest file.
"""

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
print("🟢 preprocess_job.py starting...", flush=True)

# Parse the manifest path before Hydra gets control (made absolute before Hydra may change cwd).
# Everything else on the command line is a Hydra override and is passed on to @hydra.main;
# previously sys.argv was reset to [prog], which silently dropped every override.
MANIFEST_PATH, HYDRA_OVERRIDES = split_job_argv()
print(f"🟢 Hydra overrides for this job: {HYDRA_OVERRIDES}", flush=True)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="vectorize_preprocess.yaml")
def main(cfg: DictConfig):
    # Load the subset manifest for this job
    with open(MANIFEST_PATH, "r") as f:
        subset_manifest = json.load(f)

    data_cfg = cfg.data
    preprocess_cfg = cfg.preprocess

    # Build paths dict in expected format
    paths = {
        "eos_vec_dir": data_cfg.paths.eos_vec_dir,
        "tmp_preproc_dir": data_cfg.paths.tmp_preproc_dir,
        "eos_preproc_dir": data_cfg.paths.eos_preproc_dir,
    }

    # Build class -> folder mapping
    to_classify = data_cfg.to_classify               # {"QCD": "QCD inclusive", ...}
    # {"QCD inclusive": "QCD_HT50toInf", ...}; a class made of several folders maps to its own name
    process_to_folder, _ = class_folders(data_cfg.process_to_folder, to_classify)
    print(f"🟢 Composed data.label={data_cfg.label}, eos_preproc_dir={data_cfg.paths.eos_preproc_dir}", flush=True)
    check_manifest_folders(subset_manifest, [process_to_folder[c] for c in to_classify], data_cfg.label)


    # Instantiate preprocessing pipeline
    pipeline = PreprocessingPipeline(
        paths=paths,
        preprocess_cfg=preprocess_cfg,
        process_to_folder=process_to_folder,
        class_order=to_classify,
        device="cpu",
    )

    # Load already-fitted normalization stats (you created them with mode=fit_only)
    stats = pipeline._load_stats_json()
    print(f"🟢 Loaded stats from {pipeline.stats_out}")

    # Apply only to this subset
    pipeline.apply_manifest(subset_manifest, stats)
    print("✅ preprocess_job.py completed subset.")


if __name__ == "__main__":
    main()
