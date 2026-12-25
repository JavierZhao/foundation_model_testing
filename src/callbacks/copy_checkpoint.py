"""Copy the best checkpoint to another directory when the fit ends or fails.

For jobs whose shared volume is slow to write (NRP: some nodes write to the CephFS volume at about
0.1 MB/s at times, and a checkpoint per epoch then stalls training). Such a job points
`callbacks.model_checkpoint.dirpath` at the pod's local disk; this callback then puts the best
checkpoint in `dst` (the usual `<output_dir>/checkpoints`) once: when the fit ends, before the test
stage, and also when the fit raises. A no-op when the checkpoints are already written to `dst`,
so runs that do not move `dirpath` are unaffected.

Only the best checkpoint is copied, not `last.ckpt`. If the pod is killed outright, nothing reaches
`dst`.

Resuming (`ckpt_path=<a copied checkpoint>`) in a new pod: the checkpoint's saved ModelCheckpoint state
names the best file on the old pod's disk, which is gone (Lightning restores that path even when the
checkpoint folder has changed). At fit start the file is put back, in the current checkpoint folder, from
the checkpoint being resumed (a copied checkpoint is the best one of its run), so a resumed run that
never improves still tests and keeps its best checkpoint. A failure to put it back is a warning only.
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
        if not best:
            return
        if not os.path.isfile(best):
            log.warning(f"Best checkpoint {best} does not exist; nothing copied to {self.dst}")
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

    def on_fit_start(self, trainer, pl_module) -> None:
        ckpt = getattr(trainer, "checkpoint_callback", None)
        best = (getattr(ckpt, "best_model_path", "") or "") if ckpt is not None else ""
        if not best or os.path.isfile(best) or getattr(trainer, "global_rank", 0) != 0:
            return
        resumed = getattr(trainer, "ckpt_path", None)
        lost = (f"Resumed state names the best checkpoint {best}, which does not exist. If no later epoch "
                f"improves on it, there is no best checkpoint to test or keep.")
        if not (resumed and os.path.isfile(resumed) and Path(resumed).name == Path(best).name):
            log.warning(lost)
            return
        # the old folder may not exist or be writable here (a pod's /scratch): use the current one
        target = Path(ckpt.dirpath) / Path(best).name if getattr(ckpt, "dirpath", None) else Path(best)
        try:
            # the checkpoint being resumed may already sit in the current folder: nothing to copy then
            if not (target.is_file() and os.path.samefile(resumed, target)):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(resumed, target)
        except OSError as e:
            log.warning(f"{lost} (could not restore it to {target}: {e})")
            return
        if str(target) != best:  # keep the bookkeeping that names the old path consistent
            ckpt.best_model_path = str(target)
            if best in getattr(ckpt, "best_k_models", {}):
                ckpt.best_k_models[str(target)] = ckpt.best_k_models.pop(best)
            if getattr(ckpt, "kth_best_model_path", "") == best:
                ckpt.kth_best_model_path = str(target)
        log.info(f"Resumed state names {best}, which did not exist; restored it as {target} from {resumed}")

    def on_fit_end(self, trainer, pl_module) -> None:
        self._copy(trainer)

    def on_exception(self, trainer, pl_module, exception) -> None:
        try:
            self._copy(trainer)
        except Exception as e:  # never hide the original error
            log.warning(f"Could not copy the best checkpoint to {self.dst}: {e}")
