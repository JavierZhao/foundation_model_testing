# src/preprocessing/normalization.py

import torch
from typing import Dict, Optional

# torch.quantile refuses inputs above 2**24 (~16.8M) elements, and particle-level groups at
# k ~ 2048 easily exceed that. Above this many valid values, fit on a fixed-seed random subset.
MAX_FIT_VALUES = 10_000_000
FIT_SEED = 1234


def _subsample_for_fit(valid: torch.Tensor, max_values: int = MAX_FIT_VALUES) -> torch.Tensor:
    """Return ``valid`` unchanged if small enough, else a reproducible random subset."""
    if valid.numel() <= max_values:
        return valid
    g = torch.Generator(device="cpu").manual_seed(FIT_SEED)
    idx = torch.randperm(valid.numel(), generator=g)[:max_values].to(valid.device)
    return valid[idx]


def _real(x: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
    """Which entries are real values. With ``valid`` (bool, same shape as x: True for real objects,
    from the section's count) a real zero is a value like any other. Without it, the original
    convention: every exact zero is taken to be padding."""
    return (x != 0.0) if valid is None else valid


##########################################
# Base Class
##########################################

class NormalizerBase:
    """``valid`` (optional, bool, same shape as x) marks real entries; padded entries are left out of
    the fit and stay exactly 0 in the output. Without it, see ``_real``."""

    def fit(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None):
        raise NotImplementedError

    def transform(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError

    def fit_transform(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        self.fit(x, valid)
        return self.transform(x, valid)

    def state_dict(self) -> Dict:
        raise NotImplementedError

    def load_state_dict(self, state: Dict):
        raise NotImplementedError


##########################################
# Standard Normalization: (x - mean) / std
##########################################

class StandardScaler(NormalizerBase):
    def __init__(self, epsilon: float = 1e-6):
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.epsilon = epsilon

    def fit(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None):
        mask = _real(x, valid)
        valid = _subsample_for_fit(x[mask])
        if valid.numel() > 0:
            self.mean = valid.mean(dim=0)
            self.std = valid.std(dim=0) + self.epsilon
        else:
            self.mean = torch.tensor(0.0, device=x.device)
            self.std = torch.tensor(1.0, device=x.device)

    def transform(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = _real(x, valid)
        x_new = torch.zeros_like(x)
        if mask.any():
            x_new[mask] = (x[mask] - self.mean) / self.std
        return x_new

    def state_dict(self) -> Dict:
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, state: Dict):
        self.mean = state["mean"]
        self.std = state["std"]


##########################################
# Robust Normalization: (x - median) / IQR
##########################################

class RobustScaler(NormalizerBase):
    def __init__(self, epsilon: float = 1e-6):
        self.median: Optional[torch.Tensor] = None
        self.iqr: Optional[torch.Tensor] = None
        self.epsilon = epsilon

    def fit(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None):
        mask = _real(x, valid)
        valid = _subsample_for_fit(x[mask])
        if valid.numel() > 0:
            self.median = valid.median(dim=0).values
            q75 = torch.quantile(valid, 0.75, dim=0)
            q25 = torch.quantile(valid, 0.25, dim=0)
            iqr = q75 - q25
            if iqr > self.epsilon:
                self.iqr = iqr
            else:
                # A feature that is nearly always one value has no interquartile range (PUPPI
                # candidates: mass is mostly the pion mass, PuppiW mostly 1). Dividing by epsilon
                # instead turned such columns into values around 1e5, so fall back to the standard
                # deviation, and to 1 for a constant feature.
                std = valid.float().std() if valid.numel() > 1 else torch.tensor(0.0, device=x.device)
                self.iqr = std if std > self.epsilon else torch.tensor(1.0, device=x.device)
                print(f"⚠️ RobustScaler: interquartile range is {float(iqr):.3g} (nearly constant feature); "
                      f"scaling by {float(self.iqr):.4g} (standard deviation, or 1 if constant) instead")
        else:
            self.median = torch.tensor(0.0, device=x.device)
            self.iqr = torch.tensor(1.0, device=x.device)

    def transform(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = _real(x, valid)
        x_new = torch.zeros_like(x)
        if mask.any():
            x_new[mask] = (x[mask] - self.median) / self.iqr
        return x_new

    def state_dict(self) -> Dict:
        return {"median": self.median, "iqr": self.iqr}

    def load_state_dict(self, state: Dict):
        self.median = state["median"]
        self.iqr = state["iqr"]


##########################################
# Min-Max Normalization: (x - min) / (max - min)
##########################################

class MinMaxScaler(NormalizerBase):
    def __init__(self, epsilon: float = 1e-6):
        self.min = None
        self.max = None
        self.epsilon = epsilon

    def fit(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None):
        # without ``valid`` every entry counts, padding included (original behaviour)
        vals = x if valid is None else x[valid]
        if vals.numel() == 0:
            self.min, self.max = torch.tensor(0.0, device=x.device), torch.tensor(1.0, device=x.device)
            return
        self.min = vals.min(dim=0).values
        self.max = vals.max(dim=0).values

    def transform(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = (x - self.min) / (self.max - self.min + self.epsilon)
        return out if valid is None else torch.where(valid, out, torch.zeros_like(out))

    def state_dict(self) -> Dict:
        return {"min": self.min, "max": self.max}

    def load_state_dict(self, state: Dict):
        self.min = state["min"]
        self.max = state["max"]

##########################################
# Identity Normalization (None)
##########################################

class IdentityScaler(NormalizerBase):
    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon

    def fit(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None):
        pass

    def transform(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        return x

    def state_dict(self) -> Dict:
        return {}

    def load_state_dict(self, state: Dict):
        pass


##########################################
# Normalizer Registry
##########################################

NORMALIZER_REGISTRY = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
    "none": IdentityScaler,
}

def create_normalizer(name: str, epsilon: float = 1e-6) -> NormalizerBase:
    if name not in NORMALIZER_REGISTRY:
        raise ValueError(f"Unknown normalizer '{name}'. Available: {list(NORMALIZER_REGISTRY.keys())}")
    return NORMALIZER_REGISTRY[name](epsilon=epsilon)
