"""Keep only the first k objects of selected feature-map sections at load time.

Vectorization stores objects pT-sorted and zero-padded at the end, so the first k slots of a
section are exactly what vectorizing with ``topk=k`` would have produced. Data can therefore be
vectorized once at the largest k and sliced to smaller k when loading.

Slicing shifts the offsets of every later section, so the column selection (for the dataset)
and the rewritten feature map (for the model) must come from the same call.
"""

from copy import deepcopy
from typing import Dict, Optional, Tuple

import numpy as np


def slice_feature_map(
    feature_map: Dict[str, dict], max_tokens: Optional[Dict[str, int]]
) -> Tuple[Optional[np.ndarray], Dict[str, dict]]:
    """Return ``(column_index, new_feature_map)``.

    ``max_tokens`` maps section name -> number of leading objects to keep, e.g.
    ``{"particles": 512}``. Sections not listed are kept whole. The section's count column (if
    any) is kept and still holds the full object count, so a padding mask built as
    ``arange(k) < count`` stays correct after slicing. Returns ``(None, feature_map)`` when there
    is nothing to slice.

    ``0`` drops the section altogether, its count column included, so the model gets no input
    from it (``{"particles": 0}``: jets, leptons, photons and MET only). At least one section
    must remain.

    ``"count"`` drops the section's objects but keeps its count column (``{"particles": "count"}``:
    the model sees how many particles there are, and nothing else about them). The section stays
    in the feature map with ``topk`` 0. Only for sections that have a count.
    """
    if not max_tokens:
        return None, feature_map

    unknown = sorted(set(max_tokens) - set(feature_map))
    if unknown:
        raise KeyError(f"max_tokens names unknown sections {unknown}; known: {list(feature_map)}")

    index_parts = []
    new_fm = {}
    offset = 0
    for name, sec in feature_map.items():
        start, end = int(sec["start"]), int(sec["end"])
        topk = sec.get("topk")
        has_count = bool(sec.get("count", False))
        width = len(sec["columns"])
        new_sec = deepcopy(sec)

        spec = max_tokens.get(name)
        count_only = isinstance(spec, str) and spec.strip().lower() == "count"
        if count_only:
            if not has_count or topk is None:
                raise ValueError(f"max_tokens[{name!r}] = 'count', but section {name} has no count column")
            cols = [start + int(topk) * width]  # count sits after all topk objects
            new_sec["topk"] = 0
        elif spec is not None and int(spec) == 0:
            continue  # section dropped: no columns, no feature-map entry
        elif spec is not None and topk is not None:
            k = int(spec)
            if k < 0:
                raise ValueError(f"max_tokens[{name!r}] must be 0 (drop the section) or positive, got {k}")
            k = min(k, int(topk))
            cols = list(range(start, start + k * width))
            if has_count:
                cols.append(start + int(topk) * width)  # count sits after all topk objects
            if len(cols) != (k * width + int(has_count)):
                raise RuntimeError(f"bad slice for section {name}")
            new_sec["topk"] = k
        else:
            cols = list(range(start, end))

        new_sec["start"] = offset
        new_sec["end"] = offset + len(cols)
        offset += len(cols)
        new_fm[name] = new_sec
        index_parts.append(np.asarray(cols, dtype=np.int64))

    if not index_parts:
        raise ValueError(f"max_tokens {dict(max_tokens)} drops every section")
    return np.concatenate(index_parts), new_fm
