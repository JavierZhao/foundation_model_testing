"""Generic Lightning module for the efficient-attention backbones on COLLIDE-2V.

net = COLLIDE2VEfficientNet(COLLIDE2VTokenizer, backbone): the shared tokenizer turns the flat
feature vector into (tokens, padding mask[, (eta, phi) coords]) and the backbone (SAL-T,
Linformer, PHAT-JeT, JEDI-Linear, sliding window; see src/models/components/) maps them to
logits. The backbone comes from Hydra as a partial (``_partial_: true``) and is completed in
``setup`` with in_dim, num_classes and seq_len, which depend on the datamodule's feature map.

Everything else (metrics, logging, optimizer / scheduler) is inherited from
COLLIDE2VTransformerLitModule.
"""
from typing import Any, Callable, Dict, Optional

import json
import os

import torch
import torch.nn as nn
from torchmetrics import ROC, MaxMetric, MeanMetric
from torchmetrics.classification import F1Score, MulticlassAUROC
from torchmetrics.classification.accuracy import Accuracy

from .collide2v_tinytransformer import COLLIDE2VTransformerLitModule
from .components.tokenizer import COLLIDE2VTokenizer


class COLLIDE2VEfficientNet(nn.Module):
    """Tokenizer + backbone: (B, feature_dim) -> logits (B, num_classes)."""

    def __init__(self, tokenizer: COLLIDE2VTokenizer, backbone: nn.Module):
        super().__init__()
        self.tokenizer = tokenizer
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens, mask = self.tokenizer(x)
        coords = self.tokenizer.token_coords(x) if getattr(self.backbone, "needs_coords", False) else None
        return self.backbone(tokens, mask, coords)


class COLLIDE2VEfficientLitModule(COLLIDE2VTransformerLitModule):
    def __init__(
        self,
        backbone: Callable[..., nn.Module],
        optimizer: Callable,
        scheduler: Optional[Callable],
        compile: bool,
        token_dim: int = 64,
        use_padding_mask: bool = True,
    ) -> None:
        """
        :param backbone: partial of a backbone class taking (in_dim, num_classes, seq_len, ...).
        :param token_dim: tokenizer output width (the backbone's in_dim).
        :param use_padding_mask: mask padded objects (needs count: true on padded groups and
            norm_stats.json); False treats every slot as a real token.
        """
        # skip the parent's __init__ (it takes the TinyTransformer arguments). The zero-argument
        # super() also gives this frame the __class__ cell save_hyperparameters needs.
        super(COLLIDE2VTransformerLitModule, self).__init__()
        assert __class__ is COLLIDE2VEfficientLitModule
        self.save_hyperparameters(logger=False)

        self.normalizer = None
        self.net = None
        self.criterion = nn.CrossEntropyLoss()
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_acc_best = MaxMetric()
        self.val_auroc_best = MaxMetric()

    def build_net(self, feature_map: Dict[str, Any], num_classes: int,
                  count_norm: Optional[Dict[str, Any]] = None) -> COLLIDE2VEfficientNet:
        tokenizer = COLLIDE2VTokenizer(feature_map, d_model=self.hparams.token_dim,
                                       use_padding_mask=self.hparams.use_padding_mask, count_norm=count_norm)
        backbone = self.hparams.backbone(in_dim=self.hparams.token_dim, num_classes=num_classes,
                                         seq_len=tokenizer.num_tokens)
        return COLLIDE2VEfficientNet(tokenizer, backbone)

    def setup(self, stage: str) -> None:
        if self.trainer and getattr(self.trainer, "datamodule", None):
            dm = self.trainer.datamodule
            num_classes = getattr(dm, "num_classes", None)
            eos_preproc_dir = getattr(dm, "paths", None)["eos_preproc_dir"]
            # The datamodule's map reflects any max_tokens slicing; fall back to the file.
            feature_map = getattr(dm, "feature_map", None)
            if feature_map is None:
                with open(os.path.join(eos_preproc_dir, "feature_map.json"), "r") as f:
                    feature_map = json.load(f)

            count_norm = None
            if self.hparams.use_padding_mask:
                count_norm = self._count_norm_from_stats(eos_preproc_dir, feature_map)

            self.normalizer = nn.Identity()
            self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
            self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
            self.val_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")
            self.val_roc = ROC(task="multiclass", num_classes=num_classes)
            self.val_auroc = MulticlassAUROC(num_classes=num_classes)
            self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

            self.net = self.build_net(feature_map, num_classes, count_norm)

        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)
