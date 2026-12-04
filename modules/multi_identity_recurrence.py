# Modified for the AETERNAE PYRO MIR public reference candidate; see REVIEW.md.
"""Apply independent MIR modules without pooling identities together."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class IdentityBankRuntime:
    module: torch.nn.Module
    memory: torch.Tensor
    mask: torch.Tensor
    person_id: str


def validate_exclusive_masks(
    masks: Iterable[torch.Tensor],
    overlap_tolerance: float = 1e-4,
) -> None:
    prepared = list(masks)
    if any(mask.numel() == 0 or not bool(torch.isfinite(mask).all()) for mask in prepared):
        raise ValueError("identity masks must be nonempty and finite")
    prepared = [mask.float().clamp(0, 1) for mask in prepared]
    if len(prepared) < 2:
        return
    for index, left in enumerate(prepared):
        if left.numel() == 0 or float(left.max().item()) <= 0.0:
            raise ValueError(f"identity mask {index} has no active tokens")
        for right_index in range(index + 1, len(prepared)):
            right = prepared[right_index]
            if left.shape != right.shape:
                raise ValueError("multi-identity masks must have matching shapes")
            overlap = float((left * right).max().item())
            if overlap > overlap_tolerance:
                raise ValueError(
                    "multi-identity masks overlap; identity authority must be exclusive")


def apply_identity_banks(
    hidden: torch.Tensor,
    banks: Iterable[IdentityBankRuntime],
) -> torch.Tensor:
    banks = tuple(banks)
    validate_exclusive_masks(bank.mask for bank in banks)
    for bank in banks:
        hidden = bank.module(hidden, bank.memory, bank.mask)
    return hidden
