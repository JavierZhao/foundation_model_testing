"""Which checkpoint the test stage of src/train.py uses, and that test=false skips it."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import src.train as train_mod


def _run(monkeypatch, tmp_path, best="/run/checkpoints/epoch_007.ckpt", **flags):
    trainer = MagicMock()
    trainer.callback_metrics = {}
    trainer.checkpoint_callback = SimpleNamespace(best_model_path=best)
    monkeypatch.setattr(train_mod.hydra.utils, "instantiate", lambda cfg, **kw: trainer if kw else MagicMock())
    monkeypatch.setattr(train_mod, "instantiate_callbacks", lambda cfg: [])
    monkeypatch.setattr(train_mod, "instantiate_loggers", lambda cfg: [])
    cfg = OmegaConf.create({"data": {"_target_": "d"}, "model": {"_target_": "m"}, "trainer": {"_target_": "t"},
                            "paths": {"output_dir": str(tmp_path)}, "train": True, "test": True, "ckpt_path": None,
                            **flags})
    train_mod.train(cfg)
    return trainer


def test_after_a_fit_the_best_checkpoint_is_tested(monkeypatch, tmp_path):
    trainer = _run(monkeypatch, tmp_path)
    assert trainer.fit.call_args.kwargs["ckpt_path"] is None
    assert trainer.test.call_args.kwargs["ckpt_path"] == "/run/checkpoints/epoch_007.ckpt"
    assert trainer.test.call_args.kwargs["weights_only"] is False


def test_after_a_resumed_fit_the_best_checkpoint_is_tested_not_the_one_resumed_from(monkeypatch, tmp_path):
    trainer = _run(monkeypatch, tmp_path, ckpt_path="/old/checkpoints/epoch_003.ckpt")
    assert trainer.fit.call_args.kwargs["ckpt_path"] == "/old/checkpoints/epoch_003.ckpt"
    assert trainer.test.call_args.kwargs["ckpt_path"] == "/run/checkpoints/epoch_007.ckpt"


def test_test_only_uses_the_named_checkpoint(monkeypatch, tmp_path):
    trainer = _run(monkeypatch, tmp_path, train=False, ckpt_path="/old/checkpoints/epoch_003.ckpt")
    trainer.fit.assert_not_called()
    assert trainer.test.call_args.kwargs["ckpt_path"] == "/old/checkpoints/epoch_003.ckpt"


@pytest.mark.parametrize("flags,best", [({}, ""), ({"train": False}, "/run/checkpoints/epoch_007.ckpt")])
def test_without_a_checkpoint_the_current_weights_are_tested(monkeypatch, tmp_path, flags, best):
    trainer = _run(monkeypatch, tmp_path, best=best, **flags)
    assert trainer.test.call_args.kwargs["ckpt_path"] is None


def test_test_false_skips_the_test_stage(monkeypatch, tmp_path):
    trainer = _run(monkeypatch, tmp_path, test=False)
    trainer.fit.assert_called_once()
    trainer.test.assert_not_called()
