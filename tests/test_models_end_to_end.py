"""Every model config through a real (tiny) fit + best-checkpoint test with the experiment's own callbacks.

Two failures reached the cluster because nothing ran this path locally: the test stage could not load the
checkpoint of a backbone-partial model, and tinyMLP did not return the outputs the callbacks read.
"""
import json

import lightning as L
import pytest
import rootutils
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, TensorDataset

from src.utils import instantiate_callbacks
from tests.test_efficient_models import _event_batch, _fm

MODELS = ["tinyTransformer", "tinyMLP", "deep_sets", "jedi_linear", "linformer", "salt", "phat_jet", "sliding_window"]


class TinyData(L.LightningDataModule):
    def __init__(self, preproc_dir, classnames):
        super().__init__()
        self.classnames, self.num_classes = list(classnames), len(classnames)
        self.paths = {"eos_preproc_dir": str(preproc_dir)}
        self.feature_map = _fm(4)
        x = torch.cat([_event_batch(4) for _ in range(8)])
        self.vlen = x.shape[1]
        self.ds = TensorDataset(x, torch.arange(len(x)) % self.num_classes)

    def train_dataloader(self):
        return DataLoader(self.ds, batch_size=8)

    val_dataloader = test_dataloader = train_dataloader


# ("deep_sets", True): as a k8s train Job runs it, with the checkpoints on a local disk (scripts/k8s_jobs.py)
@pytest.mark.parametrize("model,local_ckpt", [(m, False) for m in MODELS] + [("deep_sets", True)])
def test_fit_and_test_with_the_experiment_callbacks(model, local_ckpt, tmp_path, monkeypatch):
    monkeypatch.delenv("C2V_STATUS_FILE", raising=False)
    root = rootutils.find_root(search_from=__file__, indicator=".project-root")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[
            "experiment=hf_pilot_t2_weighted", f"model={model}", f"paths.output_dir={tmp_path}"]
            + ([f"callbacks.model_checkpoint.dirpath={tmp_path}/scratch"] if local_ckpt else []))
    GlobalHydra.instance().clear()
    # how the count column was normalized (read by the padding mask); _event_batch stores count / 11
    (tmp_path / "norm_stats.json").write_text(json.dumps({
        "_meta": {"normalization_mode_per_feature_group": {"count": "minmax"}},
        "block_group_stats": {"particles.count": {"min": 0.0, "max": 11.0}}}))
    dm = TinyData(tmp_path, cfg.data.to_classify)
    module = instantiate(cfg.model)
    callbacks = instantiate_callbacks(cfg.callbacks)
    trainer = L.Trainer(max_epochs=1, accelerator="cpu", callbacks=callbacks, logger=CSVLogger(str(tmp_path)),
                        default_root_dir=str(tmp_path), log_every_n_steps=1)
    trainer.fit(module, dm)
    best = trainer.checkpoint_callback.best_model_path
    assert best
    on_volume = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    if local_ckpt:  # written to the local folder; the best one copied to the run folder before the test stage
        assert best.startswith(f"{tmp_path}/scratch/") and on_volume == [best.rsplit("/", 1)[1]]
    else:
        assert best.startswith(f"{tmp_path}/checkpoints/") and "last.ckpt" in on_volume
    trainer.test(model=module, datamodule=dm, ckpt_path=best, weights_only=False)  # as src/train.py does
    metrics = trainer.callback_metrics
    assert "test/acc" in metrics and torch.isfinite(metrics["test/loss"])
    assert (tmp_path / "test_predictions" / "test_logits_and_labels.npz").exists()
