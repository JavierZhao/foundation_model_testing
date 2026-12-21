"""Helpers for batch jobs (vectorize / preprocess) that take a manifest path plus Hydra overrides.

Jobs used to drop every Hydra override (``sys.argv = [sys.argv[0]]``), so each job composed
``configs/vectorize_preprocess.yaml`` with its defaults whatever the submit command said.
These helpers keep the overrides and forward them from the submit scripts to the jobs.
"""

import argparse
import os
import shlex
import sys
from typing import Iterable, List, Tuple


def split_job_argv(argv: List[str] | None = None) -> Tuple[str, List[str]]:
    """Parse ``--manifest-path`` and return ``(abs_manifest_path, hydra_overrides)``.

    Also rewrites ``sys.argv`` to ``[prog] + overrides`` so that ``@hydra.main`` applies them.
    """
    argv = sys.argv if argv is None else argv
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--manifest-path", type=str, required=True)
    args, overrides = parser.parse_known_args(argv[1:])
    sys.argv = [argv[0]] + overrides
    return os.path.abspath(args.manifest_path), overrides


def task_overrides() -> List[str]:
    """Overrides given on the command line of the current Hydra app (empty outside Hydra)."""
    try:
        from hydra.core.hydra_config import HydraConfig

        return list(HydraConfig.get().overrides.task)
    except Exception:
        return []


def condor_arguments(args: Iterable[str]) -> str:
    """Render arguments in HTCondor's quoted syntax: ``"'a' 'b c' 'x=[1, 2]'"``.

    Inside the double quotes each argument is wrapped in single quotes; a literal single quote is
    written as two single quotes and a literal double quote as two double quotes.
    """
    parts = []
    for a in args:
        a = str(a).replace("'", "''").replace('"', '""')
        parts.append(f"'{a}'")
    return '"' + " ".join(parts) + '"'


def shell_join(args: Iterable[str]) -> str:
    """Quote arguments for embedding in a ``bash -c`` string."""
    return " ".join(shlex.quote(str(a)) for a in args)


def check_manifest_folders(manifest: dict, allowed_folders: Iterable[str], label: str) -> None:
    """Fail if the manifest names a class folder the composed config does not know.

    A mismatch means the job composed a different experiment than the one the manifest was built
    for (e.g. overrides were lost); without this check such folders are silently skipped.
    """
    allowed = set(allowed_folders)
    unknown = sorted(set(manifest) - allowed)
    if unknown:
        raise RuntimeError(
            f"Manifest folders {unknown} are not in the composed config (data.label={label!r}, "
            f"known folders={sorted(allowed)}). Were the Hydra overrides passed to the job?"
        )
