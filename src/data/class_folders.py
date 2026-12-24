"""Classes whose raw files sit in several dataset folders.

In COLLIDE-2V v2.0 some processes are produced in bins, one folder per bin (QCD in HT bins,
Drell-Yan in mass bins). ``data.process_to_folder`` may therefore map a class to a list:

    "QCD_inclusive": ["QCD_HT100to250", "QCD_HT250to500", ...]

Only the input side is multi-folder. Such a class is vectorized and preprocessed into ONE folder,
named after the class, so everything downstream (split manifests keyed by folder, the loader's
per-class quota and file slots, the event check) keeps seeing one folder per class. A class mapped
to a single folder name behaves exactly as before.

Split-manifest entries of a merged class carry their source folder, and a row cap when only part
of a file is wanted:

    "QCD_HT100to250/QCD_HT100to250-NEVENT5000-RS1.parquet"          whole file
    "QCD_HT100to250/QCD_HT100to250-NEVENT5000-RS1.parquet:1667"     first 1667 events

Both are vectorized to ``<split>/<class>/<file name>_x.npy``.
"""
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def source_folders(value) -> List[str]:
    """Dataset folders behind one ``process_to_folder`` value (a name or a list of names)."""
    if isinstance(value, str):
        return [value]
    folders = [str(v) for v in value]
    if not folders:
        raise ValueError("a class mapped to a list needs at least one folder")
    if len(set(folders)) != len(folders):
        raise ValueError(f"folder listed twice: {folders}")
    return folders


def class_folders(process_to_folder: Mapping, classes: Optional[Iterable[str]] = None
                  ) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """``(folder_map, sources)`` for ``classes`` (default: every class in the mapping).

    folder_map: class -> the one folder its vectorized / preprocessed files live in (the dataset
        folder for a single-folder class, the class name for a merged class).
    sources: that folder -> its dataset folders, for merged classes only.
    """
    classes = list(process_to_folder) if classes is None else list(classes)
    folder_map, sources = {}, {}
    for c in classes:
        value = process_to_folder[c]
        if isinstance(value, str):
            folder_map[c] = value
        else:
            if "/" in c or ":" in c:
                raise ValueError(f"class {c!r} spans several folders, so its name is used as a folder: no '/' or ':'")
            folder_map[c] = c
            sources[c] = source_folders(value)
    owners: Dict[str, str] = {}
    for c, f in folder_map.items():
        if f in owners:
            raise ValueError(f"classes {owners[f]!r} and {c!r} would both be written to folder {f!r}")
        owners[f] = c
    return folder_map, sources


def parse_entry(entry: str) -> Tuple[Optional[str], str, Optional[int]]:
    """``(path relative to the dataset dir or None, file name, row cap or None)`` of a manifest entry.

    A plain file name (single-folder class) gives ``(None, name, None)``: the caller joins it
    with the class folder, as before."""
    max_rows = None
    head, sep, tail = entry.rpartition(":")
    if sep and tail.isdigit():
        entry, max_rows = head, int(tail)
    if "/" in entry:
        return entry, os.path.basename(entry), max_rows
    return None, entry, max_rows


def entry_source(folder: str, entry: str) -> Tuple[str, str]:
    """``(dataset folder, file name)`` a manifest entry of ``folder`` is read from."""
    rel, fname, _ = parse_entry(entry)
    return (os.path.dirname(rel) if rel else folder), fname


def merged_items(global_filelist: Mapping, folders: Sequence[str]) -> List[Tuple[str, int]]:
    """``[("folder/file", n_events)]`` over ``folders``; file names must be unique across them
    because they all land in one output folder."""
    items, seen = [], {}
    for src in folders:
        for fn, n in global_filelist.get(src, {}).items():
            if fn in seen:
                raise ValueError(f"file name {fn!r} is in both {seen[fn]!r} and {src!r}")
            seen[fn] = src
            items.append((f"{src}/{fn}", int(n)))
    return items


def bin_shares(weights, folders: Sequence[str], total: int) -> Dict[str, int]:
    """Split ``total`` events over ``folders`` in proportion to ``weights`` ("equal" or
    ``{folder: weight}``); the shares are whole numbers that add up to ``total``."""
    if isinstance(weights, str):
        if weights != "equal":
            raise ValueError(f"bin_weights must be 'equal' or a {{folder: weight}} mapping, got {weights!r}")
        w = {f: 1.0 for f in folders}
    else:
        w = {str(k): float(v) for k, v in dict(weights).items()}
        if set(w) != set(folders):
            raise ValueError(f"bin_weights folders {sorted(w)} differ from the class's folders {sorted(folders)}")
        if min(w.values()) < 0 or sum(w.values()) <= 0:
            raise ValueError(f"bin_weights must be non-negative with a positive sum: {w}")
    norm = sum(w.values())
    exact = {f: total * w[f] / norm for f in folders}
    shares = {f: int(exact[f]) for f in folders}
    # largest remainders get the events lost to rounding down (ties: config order)
    for f in sorted(folders, key=lambda f: exact[f] - shares[f], reverse=True)[: total - sum(shares.values())]:
        shares[f] += 1
    return shares
