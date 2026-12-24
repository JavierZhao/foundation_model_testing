import argparse
import json
import hydra
import sys
import os
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.class_folders import class_folders
from src.data.utils import vectorize_to_local, get_all_cols
from src.utils.job_args import split_job_argv, check_manifest_folders

"""
Vectorize job script for vectorizing data based on a given manifest file.
"""

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
print("🟢 vectorize_job.py starting...", flush=True)

# Parse the manifest path before Hydra gets control (made absolute before Hydra may change cwd).
# Everything else on the command line is a Hydra override and is passed on to @hydra.main;
# previously sys.argv was reset to [prog], which silently dropped every override.
MANIFEST_PATH, HYDRA_OVERRIDES = split_job_argv()
print(f"🟢 Hydra overrides for this job: {HYDRA_OVERRIDES}", flush=True)

@hydra.main(version_base="1.3", config_path="../../configs", config_name="vectorize_preprocess.yaml")
def main(cfg: DictConfig):
    with open(MANIFEST_PATH, "r") as f:
        split_manifest = json.load(f)

    data_cfg = cfg.data
    to_classify = data_cfg.to_classify
    # class -> output folder (a class made of several dataset folders is written to one folder)
    folder_map, _ = class_folders(data_cfg.process_to_folder, to_classify)
    print(f"🟢 Composed data.label={data_cfg.label}, eos_vec_dir={data_cfg.paths.eos_vec_dir}", flush=True)
    check_manifest_folders(split_manifest, [folder_map[c] for c in to_classify], data_cfg.label)

    vectorize_to_local(
        base_dir=data_cfg.paths.dataset_dir,
        config=data_cfg.datasets_config,
        class_names=to_classify,
        folder_map=folder_map,
        labels_map={k: i for i, k in enumerate(to_classify)},
        all_cols=get_all_cols(data_cfg.datasets_config),
        vlen=getattr(data_cfg, "vlen", 0),
        tmp_vec_dir=data_cfg.paths.tmp_vec_dir,
        eos_vec_dir=data_cfg.paths.eos_vec_dir,
        split_counts=data_cfg.train_val_test_split_per_class,
        split_manifest=split_manifest,
        parallel_processing=True,
    )

if __name__ == "__main__":
    main()
