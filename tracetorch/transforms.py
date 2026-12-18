"""Invertible parameter mappings. Initial values are given in effective units."""
from dataclasses import dataclass
from typing import Callable

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Transform:
    """Pair a differentiable forward mapping with its initialization inverse.

    Both callables take and return one tensor, preserving dtype and device.
    The inverse runs once per initialization or intervention without
    gradients. The forward mapping must depend only on its argument so that its
    result can be cached during inference. Use ordinary forward code for gates
    depending on inputs or other parameters.
    """
    forward: Callable[[torch.Tensor], torch.Tensor]
    inverse: Callable[[torch.Tensor], torch.Tensor]

    def __post_init__(self):
        if not callable(self.forward) or not callable(self.inverse):
            raise TypeError("Both transform functions must be callable")

    def __call__(self, raw):
        return self.forward(raw)


def _working_precision(x):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise TypeError("Expected a floating-point tensor")
    # Some older CPU kernels lack low precision expm1, logit or softplus.
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _sigmoid(x):
    return torch.sigmoid(_working_precision(x)).to(x.dtype)


def _softplus(x):
    return F.softplus(_working_precision(x)).to(x.dtype)


def _logit(x):
    work = _working_precision(x)
    if not ((work > 0) & (work < 1)).all():
        raise ValueError("Expected values strictly between 0 and 1")
    raw = torch.logit(work).to(x.dtype)
    recovered = _sigmoid(raw)
    if not ((recovered > 0) & (recovered < 1)).all():
        raise ValueError("Decay rounds to an endpoint. Use higher precision or a less extreme value.")
    return raw


def _inverse_softplus(x):
    work = _working_precision(x)
    if not (torch.isfinite(work) & (work > 0)).all():
        raise ValueError("Expected finite, strictly positive values")
    # expm1 preserves precision near zero. The negative exponent avoids overflow.
    # Match softplus's linear branch above its default threshold.
    inverse = work + torch.log(-torch.expm1(-work))
    raw = torch.where(work > 20, work, inverse).to(x.dtype)
    if not (_softplus(raw) > 0).all():
        raise ValueError("Positive value rounds to zero. Use higher precision.")
    return raw


unit_interval = Transform(_sigmoid, _logit)
positive = Transform(_softplus, _inverse_softplus)

__all__ = ["Transform", "unit_interval", "positive"]
