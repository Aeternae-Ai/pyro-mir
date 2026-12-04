"""Mythos-inspired immutable-memory recurrence for LTX video tokens.

This is deliberately not an OpenMythos model port. It keeps LTX attention,
feed-forward layers, text conditioning, audio processing, and checkpoint keys
untouched. The only borrowed principle is stable recurrent re-injection of one
immutable conditioning memory.
"""

import torch
import torch.nn as nn

from .mir_core import (
    MIRCore,
    delta_adapter,
    match_batch,
    prepare_mask,
    project_identity,
    stable_a,
)


class MythosIdentityRecurrence(nn.Module):
    """Late video-state refresh against immutable clean identity memory."""

    FORMAT_VERSION = 1

    def __init__(self, dim=4096, reference_dim=128, rank=64, loops=2, norm_eps=1e-6):
        super().__init__()
        if loops != 2:
            raise ValueError("MIR v1 requires exactly two recurrent iterations")

        self.dim = int(dim)
        self.reference_dim = int(reference_dim)
        self.rank = int(rank)
        self.loops = int(loops)
        self.norm_eps = float(norm_eps)

        self.log_A = nn.Parameter(torch.zeros(self.dim))
        self.log_dt = nn.Parameter(torch.zeros(1))
        self.B = nn.Parameter(torch.full((self.dim,), 0.1))

        self.reference_weight = nn.Parameter(torch.empty(self.dim, self.reference_dim))
        self.reference_bias = nn.Parameter(torch.zeros(self.dim))
        self.delta_down = nn.Parameter(torch.empty(self.rank, self.dim))
        self.delta_up = nn.Parameter(torch.zeros(self.dim, self.rank))
        self.loop_embedding = nn.Parameter(torch.ones(self.loops, self.rank))
        # Exact forward parity comes from delta_up, the LoRA-style final
        # projection, not from hiding a random candidate behind a closed gate.
        self.output_gate = nn.Parameter(torch.ones(self.dim))

        nn.init.normal_(self.reference_weight, std=0.02)
        nn.init.kaiming_uniform_(self.delta_down, a=5 ** 0.5)

    @property
    def trainable_parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def stable_A(self, h):
        return stable_a(self.log_dt, self.log_A, h)

    @staticmethod
    def _match_batch(value, batch_size):
        return match_batch(value, batch_size)

    def _project_identity(self, e_id, h):
        return project_identity(
            e_id,
            h,
            self.reference_weight,
            self.reference_bias,
            self.reference_dim,
        )

    def _prepare_mask(self, mask, h):
        return prepare_mask(mask, h)

    def _delta_adapter(self, h, loop_t):
        return delta_adapter(
            h,
            loop_t,
            self.delta_down,
            self.delta_up,
            self.loop_embedding,
        )

    def forward(self, h, e_id, mask=None, diagnostics=None):
        return MIRCore.apply(
            h,
            e_id,
            mask=mask,
            log_a=self.log_A,
            log_dt=self.log_dt,
            input_gain=self.B,
            reference_weight=self.reference_weight,
            reference_bias=self.reference_bias,
            delta_down=self.delta_down,
            delta_up=self.delta_up,
            loop_embedding=self.loop_embedding,
            output_gate=self.output_gate,
            dim=self.dim,
            reference_dim=self.reference_dim,
            loops=self.loops,
            norm_eps=self.norm_eps,
            training=self.training,
            diagnostics=diagnostics,
        )


# Stable public name for code that needs to distinguish the protected MIR v1
# adapter from later MVCR correctors. This is an alias, not a subclass, so class
# behavior and checkpoint namespaces remain identical.
LegacyMIRAdapter = MythosIdentityRecurrence
