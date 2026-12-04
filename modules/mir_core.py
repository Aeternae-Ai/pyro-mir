"""Stateless tensor operations shared by legacy MIR and MVCR experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import comfy.ops


class MIRCore:
    """Reusable facade over the exact, stateless MIR v1 tensor operations.

    Parameters remain owned by the calling adapter so introducing this core
    cannot alter legacy checkpoint keys or register a second parameter set.
    """

    FORMAT_VERSION = 1

    @staticmethod
    def apply(
        hidden: torch.Tensor,
        identity_memory: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return apply_mir_recurrence(hidden, identity_memory, **kwargs)


def match_batch(value: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Repeat a conditioning tensor without changing legacy MIR semantics."""
    if value.shape[0] == batch_size:
        return value
    if value.shape[0] == 1:
        return value.expand(batch_size, *value.shape[1:])
    repeats = (batch_size + value.shape[0] - 1) // value.shape[0]
    return value.repeat(repeats, *([1] * (value.ndim - 1)))[:batch_size]


def stable_a(
    log_dt: torch.Tensor,
    log_a: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    log_dt = comfy.ops.cast_to_input(log_dt, hidden)
    log_a = comfy.ops.cast_to_input(log_a, hidden)
    return torch.exp(-torch.exp((log_dt + log_a).clamp(-20, 20)))


def project_identity(
    identity_memory: torch.Tensor,
    hidden: torch.Tensor,
    reference_weight: torch.Tensor,
    reference_bias: torch.Tensor,
    reference_dim: int,
) -> torch.Tensor:
    if identity_memory.ndim == 2:
        identity_memory = identity_memory.unsqueeze(1)
    if identity_memory.ndim != 3 or identity_memory.shape[-1] != reference_dim:
        raise ValueError(
            "MIR identity memory must be [batch, references, "
            f"{reference_dim}], got {tuple(identity_memory.shape)}")

    identity_memory = match_batch(identity_memory, hidden.shape[0]).to(
        device=hidden.device, dtype=hidden.dtype)
    weight = comfy.ops.cast_to_input(reference_weight, hidden)
    bias = comfy.ops.cast_to_input(reference_bias, hidden)
    return F.linear(identity_memory, weight, bias).mean(dim=1, keepdim=True)


def prepare_mask(mask: torch.Tensor | None, hidden: torch.Tensor) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.ndim == 2:
        mask = mask.unsqueeze(-1)
    if mask.ndim != 3 or mask.shape[-1] != 1:
        raise ValueError(
            "MIR mask must be [batch, video_tokens] or "
            f"[batch, video_tokens, 1], got {tuple(mask.shape)}")
    mask = match_batch(mask, hidden.shape[0])
    if mask.shape[1] < hidden.shape[1]:
        mask = F.pad(mask, (0, 0, 0, hidden.shape[1] - mask.shape[1]))
    elif mask.shape[1] > hidden.shape[1]:
        mask = mask[:, :hidden.shape[1]]
    return mask.to(device=hidden.device, dtype=hidden.dtype).clamp(0, 1)


def delta_adapter(
    hidden: torch.Tensor,
    loop_t: int,
    delta_down: torch.Tensor,
    delta_up: torch.Tensor,
    loop_embedding: torch.Tensor,
) -> torch.Tensor:
    down = comfy.ops.cast_to_input(delta_down, hidden)
    up = comfy.ops.cast_to_input(delta_up, hidden)
    loop_scale = comfy.ops.cast_to_input(loop_embedding[loop_t], hidden)
    features = F.silu(F.linear(hidden, down) * loop_scale)
    return F.linear(features, up)


def apply_mir_recurrence(
    hidden: torch.Tensor,
    identity_memory: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    log_a: torch.Tensor,
    log_dt: torch.Tensor,
    input_gain: torch.Tensor,
    reference_weight: torch.Tensor,
    reference_bias: torch.Tensor,
    delta_down: torch.Tensor,
    delta_up: torch.Tensor,
    loop_embedding: torch.Tensor,
    output_gate: torch.Tensor,
    dim: int,
    reference_dim: int,
    loops: int,
    norm_eps: float,
    training: bool,
    diagnostics: list[dict] | None = None,
) -> torch.Tensor:
    """Run the exact MIR v1 recurrence with parameters owned by its caller."""
    if hidden.ndim != 3 or hidden.shape[-1] != dim:
        raise ValueError(
            f"MIR video state must be [batch, tokens, {dim}], "
            f"got {tuple(hidden.shape)}")

    if not training and torch.count_nonzero(delta_up).item() == 0:
        return hidden

    identity_memory = project_identity(
        identity_memory,
        hidden,
        reference_weight,
        reference_bias,
        reference_dim,
    )
    mask = prepare_mask(mask, hidden)
    a_value = stable_a(log_dt, log_a, hidden).view(1, 1, -1)
    b_value = comfy.ops.cast_to_input(input_gain, hidden).view(1, 1, -1)
    gate = comfy.ops.cast_to_input(output_gate, hidden).view(1, 1, -1)

    for loop_t in range(loops):
        hidden_before = hidden
        identity_injection = b_value * identity_memory
        candidate = a_value * hidden + identity_injection
        correction_features = F.rms_norm(
            candidate - hidden, (dim,), eps=norm_eps)
        residual = delta_adapter(
            correction_features,
            loop_t,
            delta_down,
            delta_up,
            loop_embedding,
        )
        update = gate * residual
        if mask is not None:
            update = update * mask
        hidden = hidden + update
        if diagnostics is not None:
            with torch.no_grad():
                diagnostics.append({
                    "loop": loop_t,
                    "h_norm": float(hidden_before.float().norm().item()),
                    "e_id_norm": float(identity_memory.float().norm().item()),
                    "candidate_minus_h_norm": float(
                        (candidate - hidden_before).float().norm().item()),
                    "identity_injection_norm": float(
                        identity_injection.float().norm().item()),
                    "mir_residual_norm": float(update.float().norm().item()),
                    "output_gate_min": float(gate.float().min().item()),
                    "output_gate_mean": float(gate.float().mean().item()),
                    "output_gate_max": float(gate.float().max().item()),
                    "A_min": float(a_value.float().min().item()),
                    "A_mean": float(a_value.float().mean().item()),
                    "A_max": float(a_value.float().max().item()),
                    "B_min": float(b_value.float().min().item()),
                    "B_mean": float(b_value.float().mean().item()),
                    "B_max": float(b_value.float().max().item()),
                    "mask_coverage": 1.0 if mask is None else float(
                        mask.float().mean().item()),
                })
    return hidden
