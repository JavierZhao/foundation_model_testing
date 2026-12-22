"""Write a small JSON progress record for the job status page (scripts/status_page.py).

Active only when the environment variable C2V_STATUS_FILE names a path (set by
scripts/k8s_jobs.py for train Jobs, e.g. /data/status/runs/<job>.json); otherwise a no-op, so local
and lxplus runs are unaffected. Written atomically (temp file + rename) at fit start, after each
validation epoch, and at fit/test end. Contains only progress numbers and identifiers, never
config values or environment variables, since the status page is public.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from lightning import Callback


def _scalar(v) -> Optional[float]:
    try:
        f = float(v.detach().cpu().item() if hasattr(v, "detach") else v)
    except (TypeError, ValueError, RuntimeError):
        return None
    return f if math.isfinite(f) else None


class StatusFile(Callback):
    def __init__(self, path: Optional[str] = None, keys=("val/acc", "val/auroc", "val/loss", "train/loss",
                                                          "val/acc_best", "test/acc", "test/auroc")):
        super().__init__()
        self.path = Path(path or os.environ.get("C2V_STATUS_FILE", "")) if (path or os.environ.get("C2V_STATUS_FILE")) else None
        self.keys = tuple(keys)
        self.record: Dict[str, Any] = {}

    def _wandb_url(self, trainer) -> Optional[str]:
        for lg in getattr(trainer, "loggers", []) or []:
            if type(lg).__name__ == "WandbLogger":
                try:
                    return lg.experiment.url
                except Exception:
                    return None
        return None

    def _write(self, trainer, phase: str) -> None:
        if self.path is None or getattr(trainer, "global_rank", 0) != 0:
            return
        metrics = {k: _scalar(trainer.callback_metrics[k]) for k in self.keys if k in trainer.callback_metrics}
        self.record.update({
            "job": os.environ.get("C2V_JOB_NAME"),
            "phase": phase,
            "epoch": int(trainer.current_epoch),
            "max_epochs": trainer.max_epochs,
            "global_step": int(trainer.global_step),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wandb_url": self.record.get("wandb_url") or self._wandb_url(trainer),
            "output_dir": str(trainer.default_root_dir),
        })
        self.record.setdefault("metrics", {}).update({k: v for k, v in metrics.items() if v is not None})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps(self.record, indent=1))
        os.replace(tmp, self.path)

    def on_fit_start(self, trainer, pl_module):
        self.record["started"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._write(trainer, "training")

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._write(trainer, "training")

    def on_fit_end(self, trainer, pl_module):
        self._write(trainer, "fit done")

    def on_test_end(self, trainer, pl_module):
        self._write(trainer, "tested")

    def on_exception(self, trainer, pl_module, exception):
        self.record["error"] = type(exception).__name__
        self._write(trainer, "failed")
