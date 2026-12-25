# src/preprocessing/transforms.py

import torch
import torch.nn.functional as F
from .utils import CATEGORY_MAP  # hardcoded PID, charge, btag categories

##########################################
# Transformation Functions
##########################################

def identity(x: torch.Tensor) -> torch.Tensor:
    """Return input unchanged."""
    return x

def log1p_signed(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    log1p(abs(x)) * sign(x), mask-aware (ignores zeros / padding).
    """
    mask = x != 0.0
    x_new = torch.zeros_like(x)
    if mask.any():
        x_new[mask] = torch.log1p(torch.abs(x[mask]) + eps) * torch.sign(x[mask])
    return x_new

def trig_phi(x: torch.Tensor, valid: torch.Tensor = None) -> torch.Tensor:
    """
    Expand phi into sin(phi), cos(phi), masking padded zeros.
    Input: [N] or [N, 1]
    Output: [N, 2]

    ``valid`` (bool, same shape as x) marks real objects: a real phi of exactly 0 then becomes
    (0, 1) and only padded slots become (0, 0). Without it every exact zero is taken to be padding
    and becomes (0, 0) (original behaviour).
    """
    # Create mask for valid phi entries
    mask = (x != 0.0) if valid is None else valid

    # Compute sin and cos
    sin_x = torch.zeros_like(x)
    cos_x = torch.zeros_like(x)

    if mask.any():
        sin_x[mask] = torch.sin(x[mask])
        cos_x[mask] = torch.cos(x[mask])

    # Stack into [N, 2]
    out = torch.stack((sin_x, cos_x), dim=-1)
    return out

def one_hot_encode(x: torch.Tensor, category_type: str, valid: torch.Tensor = None) -> torch.Tensor:
    """
    One-hot encode based on hardcoded categories.

    ``valid`` (bool, same shape as x) marks real objects; padded slots then get an all-zero row.
    Without it a padded slot (raw value 0) is encoded like a real 0 (original behaviour).
    """
    categories = CATEGORY_MAP[category_type]
    cat_to_index = {cat: idx for idx, cat in enumerate(categories)}
    if valid is not None:
        # padded slots: any known category will do, their rows are zeroed below
        x = torch.where(valid, x, torch.full_like(x, categories[0]))

    # Convert to Python ints safely
    vals = [int(v.item()) for v in x]

    # --- Debug print for unexpected categories ---
    unexpected = [v for v in vals if v not in cat_to_index]
    if unexpected:
        print(f"[DEBUG] Unexpected {category_type} values detected: {sorted(set(unexpected))}")
        print(f"[DEBUG] dtype={x.dtype}, min={x.min().item()}, max={x.max().item()}")

    # Map values to indices
    # NOTE: x may be shape [batch], so iterate element-wise
    idx_tensor = torch.tensor(
        [cat_to_index[int(v)] for v in x],
        dtype=torch.long,
        device=x.device
    )
    out = F.one_hot(idx_tensor, num_classes=len(categories)).float()
    return out if valid is None else out * valid.unsqueeze(-1).to(out.dtype)

def index_encode(x: torch.Tensor, category_type: str, valid: torch.Tensor = None) -> torch.Tensor:
    """Map category values to integer indices 1..C (as float); 0 is reserved for padding.

    Vectorized with searchsorted (one_hot_encode loops over elements in Python, which is far too
    slow at particle level). ``valid`` marks real objects; padded slots get 0. Without ``valid``
    every slot is treated as real. PID 0 and charge 0 are real categories, so padding can only
    be told apart through the section's count, not from the value itself.
    Unknown category values raise, like one_hot_encode.
    """
    categories = torch.tensor(sorted(CATEGORY_MAP[category_type]), dtype=x.dtype, device=x.device)
    if valid is None:
        valid = torch.ones_like(x, dtype=torch.bool)
    vals = x[valid]
    pos = torch.searchsorted(categories, vals).clamp_max(len(categories) - 1)
    known = categories[pos] == vals
    if not bool(known.all()):
        bad = torch.unique(vals[~known]).tolist()
        raise ValueError(f"Unexpected {category_type} values for index encoding: {bad}")
    out = torch.zeros_like(x)
    out[valid] = (pos + 1).to(x.dtype)
    return out


##########################################
# Transform Registry
##########################################

TRANSFORM_REGISTRY = {
    "identity": identity,
    "log1p": log1p_signed,
    "trig": trig_phi,
    "onehot": one_hot_encode,
    "index": index_encode,
}

##########################################
# Dispatcher
##########################################

def apply_transform(x: torch.Tensor, transform_name: str, group_name: str = None, valid: torch.Tensor = None,
                    padding_from_counts: bool = False) -> torch.Tensor:
    """
    Apply a transform using the registry.
    For onehot and index, group_name must be provided to select category mapping.
    For index, ``valid`` (bool, same shape as x) marks real objects; padded slots become 0.
    With ``padding_from_counts``, trig and onehot use ``valid`` too (None = every slot is real), so
    a real zero is encoded as a value and only padded slots come out as zeros. Off by default:
    there, as before, trig takes every exact zero for padding and onehot encodes padding as a 0.
    """
    if transform_name not in TRANSFORM_REGISTRY:
        raise ValueError(f"Unknown transform '{transform_name}'. Available: {list(TRANSFORM_REGISTRY.keys())}")

    fn = TRANSFORM_REGISTRY[transform_name]

    if transform_name == "onehot":
        if group_name not in CATEGORY_MAP:
            raise ValueError(f"Onehot transform requested for group '{group_name}', but no CATEGORY_MAP defined.")
        strict = (torch.ones_like(x, dtype=torch.bool) if valid is None else valid) if padding_from_counts else None
        return fn(x, group_name, strict)
    elif transform_name == "trig" and padding_from_counts:
        return fn(x, torch.ones_like(x, dtype=torch.bool) if valid is None else valid)
    elif transform_name == "index":
        if group_name not in CATEGORY_MAP:
            raise ValueError(f"Index transform requested for group '{group_name}', but no CATEGORY_MAP defined.")
        return fn(x, group_name, valid)
    else:
        return fn(x)
