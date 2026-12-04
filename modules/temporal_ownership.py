# Modified for the AETERNAE PYRO MIR public reference candidate; see REVIEW.md.
"""Temporal ownership utilities shared by MIR and MVCR runtime paths."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _video_part(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return value[0]
    if getattr(value, "is_nested", False):
        return value.unbind()[0]
    return value


def _match_batch(value: torch.Tensor, batch_size: int) -> torch.Tensor:
    if value.shape[0] == batch_size:
        return value
    if value.shape[0] == 1:
        return value.expand(batch_size, *value.shape[1:])
    repeats = (batch_size + value.shape[0] - 1) // value.shape[0]
    return value.repeat(repeats, *([1] * (value.ndim - 1)))[:batch_size]


def mask_to_video_tokens(
    mask: torch.Tensor | None,
    video_latent: torch.Tensor,
    denoise_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Map static or time-varying ownership masks to LTX video tokens.

    Comfy masks normally use ``[frames, height, width]``. Historically MIR
    interpreted that first dimension only as a sample batch, so a video mask
    was collapsed to its first frame when the diffusion batch was one. This
    function preserves the old single-frame/static contract while treating a
    multi-frame mask as temporal ownership for a single generated video.

    Explicit batched temporal masks may be supplied as ``[B, T, H, W]``.
    Nearest-neighbor projection is intentional for temporal masks: authority
    must remain exclusive instead of being blended across people at a boundary.
    """

    if mask is None and denoise_mask is None:
        return None
    if video_latent.ndim != 5:
        raise ValueError("MIR video latent must be [batch, channels, frames, height, width]")

    batch, _, frames, height, width = video_latent.shape
    device = video_latent.device
    dtype = video_latent.dtype

    if mask is None:
        prepared = torch.ones(
            (batch, 1, frames, height, width), device=device, dtype=dtype)
    else:
        if not isinstance(mask, torch.Tensor):
            raise TypeError("MIR identity_mask must be a torch tensor")
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        if mask.ndim == 3:
            if mask.shape[0] in (1, batch):
                # Backward-compatible static mask or ordinary diffusion batch.
                spatial = _match_batch(mask, batch).unsqueeze(1).to(
                    device=device, dtype=dtype)
                spatial = F.interpolate(
                    spatial, size=(height, width), mode="bilinear",
                    align_corners=False)
                prepared = spatial.unsqueeze(2).expand(
                    batch, 1, frames, height, width)
            elif batch == 1:
                # Comfy IMAGE/MASK batches encode video time in axis zero.
                temporal = mask.unsqueeze(0).unsqueeze(0).to(
                    device=device, dtype=dtype)
                prepared = F.interpolate(
                    temporal, size=(frames, height, width), mode="nearest")
            else:
                raise ValueError(
                    "MIR temporal identity_mask [T,H,W] is only unambiguous "
                    "for diffusion batch 1; use [B,T,H,W] for batched video")
        elif mask.ndim == 4:
            if mask.shape[0] not in (1, batch):
                raise ValueError(
                    "MIR batched temporal identity_mask must have batch 1 or "
                    f"{batch}, got {mask.shape[0]}")
            temporal = _match_batch(mask, batch).unsqueeze(1).to(
                device=device, dtype=dtype)
            prepared = F.interpolate(
                temporal, size=(frames, height, width), mode="nearest")
        else:
            raise ValueError(
                "MIR identity_mask must be [H,W], [B,H,W], [T,H,W], or "
                f"[B,T,H,W], got {tuple(mask.shape)}")

    writable = _video_part(denoise_mask)
    if writable is not None:
        writable = writable.to(device=prepared.device, dtype=prepared.dtype)
        writable = F.interpolate(
            writable, size=(frames, height, width), mode="nearest")
        prepared = prepared * (writable > 0).to(prepared.dtype)
    if mask is not None and not bool(torch.isfinite(prepared).all()):
        raise ValueError("MIR identity masks must be finite")
    return prepared.reshape(batch, -1, 1)

