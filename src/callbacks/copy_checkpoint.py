"""Copy the best checkpoint to another directory when the fit ends or fails.

For jobs whose shared volume is slow to write (NRP: some nodes write to the CephFS volume at about
0.1 MB/s at times, and a checkpoint per epoch then stalls training). Such a job points
`callbacks.model_checkpoint.dirpath` at the pod's local disk; this callback then puts the best
checkpoint in `dst` (the usual `<output_dir>/checkpoints`) once: when the fit ends, before the test
stage, and also when the fit raises. A no-op when the checkpoints are already written to `dst`,
so runs that do not move `dirpath` are unaffected.

Only the best checkpoint is copied, not `last.ckpt`. If the pod is killed outright, nothing reaches
`dst`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

from lightning import Callback

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


class CopyBestCheckpoint(Callback):
    def __init__(self, dst: Optional[str] = None):
        super().__init__()
        self.dst = Path(dst) if dst else None
        self.copied: Optional[Path] = None

    def _copy(self, trainer) -> None:
        ckpt = getattr(trainer, "checkpoint_callback", None)
        if self.dst is None or ckpt is None or getattr(trainer, "global_rank", 0) != 0:
            return
        best = getattr(ckpt, "best_model_path", "") or ""
        if not best or not os.path.isfile(best):
            return
        src = Path(best)
        if src.parent.resolve() == self.dst.resolve():
            return  # checkpoints are already written to dst
        target = self.dst / src.name
        if self.copied == target and target.is_file() and target.stat().st_size == src.stat().st_size:
            return
        self.dst.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, target)
        self.copied = target
        log.info(f"Best checkpoint copied to {target}")

    def on_fit_end(self, trainer, pl_module) -> None:
        self._copy(trainer)

    def on_exception(self, trainer, pl_module, exception) -> None:
        try:
            self._copy(trainer)
        except Exception as e:  # never hide the original error
            log.warning(f"Could not copy the best checkpoint to {self.dst}: {e}")
