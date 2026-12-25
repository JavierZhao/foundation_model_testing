"""CopyBestCheckpoint: with checkpoints on a local disk, the best one still reaches the run folder."""
import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from src.callbacks.copy_checkpoint import CopyBestCheckpoint


class Tiny(L.LightningModule):
    def __init__(self, fail_at_epoch=None):
        super().__init__()
        self.net, self.fail_at_epoch = torch.nn.Linear(4, 2), fail_at_epoch

    def training_step(self, batch, _):
        if self.fail_at_epoch is not None and self.current_epoch >= self.fail_at_epoch:
            raise RuntimeError("CUDA error: unspecified launch failure")
        return torch.nn.functional.cross_entropy(self.net(batch[0]), batch[1])

    def validation_step(self, batch, _):
        # falls every epoch, so the first epoch's checkpoint stays the best one
        self.log("val/acc", 1.0 / (1 + self.current_epoch))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _fit(tmp_path, local, dst, max_epochs=3, ckpt_path=None, **model_kw):
    data = DataLoader(TensorDataset(torch.randn(8, 4), torch.arange(8) % 2), batch_size=4)
    ckpt = ModelCheckpoint(dirpath=str(local), filename="epoch_{epoch:03d}", monitor="val/acc", mode="max",
                           save_last=True, auto_insert_metric_name=False)
    trainer = L.Trainer(max_epochs=max_epochs, accelerator="cpu", callbacks=[ckpt, CopyBestCheckpoint(str(dst))],
                        logger=False, enable_progress_bar=False, enable_model_summary=False,
                        default_root_dir=str(tmp_path))
    trainer.fit(Tiny(**model_kw), data, data, ckpt_path=ckpt_path)
    return trainer


def test_best_checkpoint_is_copied_when_the_fit_ends(tmp_path):
    local, dst = tmp_path / "scratch", tmp_path / "run" / "checkpoints"
    trainer = _fit(tmp_path, local, dst)
    assert trainer.checkpoint_callback.best_model_path == str(local / "epoch_000.ckpt")
    assert sorted(p.name for p in dst.iterdir()) == ["epoch_000.ckpt"]  # the best one only, no last.ckpt or .part
    assert (dst / "epoch_000.ckpt").read_bytes() == (local / "epoch_000.ckpt").read_bytes()
    torch.load(dst / "epoch_000.ckpt", weights_only=False)["state_dict"]


def test_best_checkpoint_is_copied_when_the_fit_raises(tmp_path):
    local, dst = tmp_path / "scratch", tmp_path / "run" / "checkpoints"
    with pytest.raises(RuntimeError, match="launch failure"):
        _fit(tmp_path, local, dst, fail_at_epoch=1)
    assert sorted(p.name for p in dst.iterdir()) == ["epoch_000.ckpt"]


def test_resuming_a_copied_checkpoint_in_a_new_pod_keeps_the_best(tmp_path):
    import shutil

    local, first, second = tmp_path / "scratch", tmp_path / "run1" / "checkpoints", tmp_path / "run2" / "checkpoints"
    _fit(tmp_path, local, first, max_epochs=2)
    shutil.rmtree(local)  # the new pod's local disk is empty, but the checkpoint's saved state names a file on it
    trainer = _fit(tmp_path, local, second, max_epochs=4, ckpt_path=str(first / "epoch_000.ckpt"))
    assert trainer.current_epoch == 4  # it did resume and train on; val/acc never improves on epoch 0
    best = trainer.checkpoint_callback.best_model_path
    assert best == str(local / "epoch_000.ckpt") and (local / "epoch_000.ckpt").is_file()
    assert sorted(p.name for p in second.iterdir()) == ["epoch_000.ckpt"]
    assert (second / "epoch_000.ckpt").read_bytes() == (first / "epoch_000.ckpt").read_bytes()


@pytest.mark.parametrize("max_epochs,kept", [(1, "epoch_000.ckpt"), (4, "epoch_001.ckpt")])
def test_resuming_with_another_checkpoint_folder_when_the_old_one_is_not_writable(tmp_path, max_epochs, kept):
    import shutil

    old, first = tmp_path / "pod" / "scratch", tmp_path / "run1" / "checkpoints"
    _fit(tmp_path, old, first, max_epochs=1)
    shutil.rmtree(old)
    (tmp_path / "pod").chmod(0o555)  # e.g. a pod checkpoint resumed where /scratch cannot be created
    try:
        local, second = tmp_path / "scratch2", tmp_path / "run2" / "checkpoints"
        trainer = _fit(tmp_path, local, second, max_epochs=max_epochs, ckpt_path=str(first / "epoch_000.ckpt"))
    finally:
        (tmp_path / "pod").chmod(0o755)
    # with a new folder Lightning forgets the old best score, so the first new epoch (if any) becomes the best
    assert trainer.checkpoint_callback.best_model_path == str(local / kept)
    assert sorted(p.name for p in second.iterdir()) == [kept]
    assert (local / "epoch_000.ckpt").is_file() and not old.exists()


def test_resuming_a_checkpoint_that_already_sits_in_the_checkpoint_folder(tmp_path):
    import shutil

    old, first, second = tmp_path / "scratch", tmp_path / "run1" / "checkpoints", tmp_path / "run2" / "checkpoints"
    _fit(tmp_path, old, first, max_epochs=1)
    shutil.rmtree(old)
    before = (first / "epoch_000.ckpt").read_bytes()
    # the new run writes its checkpoints where the resumed one is; no further epoch runs
    trainer = _fit(tmp_path, first, second, max_epochs=1, ckpt_path=str(first / "epoch_000.ckpt"))
    assert trainer.checkpoint_callback.best_model_path == str(first / "epoch_000.ckpt")
    assert (first / "epoch_000.ckpt").read_bytes() == before and (second / "epoch_000.ckpt").read_bytes() == before


def test_nothing_is_copied_when_checkpoints_are_already_in_dst(tmp_path):
    dst = tmp_path / "run" / "checkpoints"
    _fit(tmp_path, dst, dst)
    assert sorted(p.name for p in dst.iterdir()) == ["epoch_000.ckpt", "last.ckpt"]


def test_no_checkpoint_or_no_destination_is_a_no_op(tmp_path):
    data = DataLoader(TensorDataset(torch.randn(8, 4), torch.arange(8) % 2), batch_size=4)
    for cb in (CopyBestCheckpoint(), CopyBestCheckpoint(str(tmp_path / "out"))):
        trainer = L.Trainer(max_epochs=1, accelerator="cpu", callbacks=[cb], logger=False, enable_checkpointing=False,
                            enable_progress_bar=False, enable_model_summary=False, default_root_dir=str(tmp_path))
        trainer.fit(Tiny(), data, data)
    assert not (tmp_path / "out").exists()
