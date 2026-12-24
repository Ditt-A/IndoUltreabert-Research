"""Controlled architectural baselines matched at ~1.86 GMACs for L=512."""

import math
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_indoultrabert.modules.projections import build_orthonormal_shared_private_basis
from looped_indoultrabert.modules.recurrence import NarrowSwiGLUBlock


class UnsharedNarrowThreeLayer(nn.Module):
    """Same projections & 1.862 GMACs as shared-private, but 3 unshared Transformer cores."""

    def __init__(self, d_model: int = 768, width: int = 256, swiglu_dim: int = 384, shared_dim: int = 64, passes: int = 3, alpha_init: float = 0.02, seed: int = 42):
        super().__init__()
        self.passes = passes
        self.shared_dim = shared_dim
        self.cores = nn.ModuleList([NarrowSwiGLUBlock(width, swiglu_dim) for _ in range(passes)])
        A, Bs, Cs = build_orthonormal_shared_private_basis(d_model, shared_dim, width - shared_dim, passes, seed)
        self.A = nn.Parameter(torch.tensor(A, dtype=torch.float32))
        self.Bs = nn.ParameterList([nn.Parameter(torch.tensor(b, dtype=torch.float32)) for b in Bs])
        self.Cs = nn.ParameterList([nn.Parameter(torch.tensor(c, dtype=torch.float32)) for c in Cs])
        init_a = math.atanh(passes * alpha_init)
        self.gate_logits = nn.Parameter(torch.full((passes,), init_a))

    def forward(self, h0: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = h0
        for k in range(self.passes):
            z = torch.cat([h @ self.A, h @ self.Bs[k]], dim=-1)
            u = self.cores[k].forward_increment(z, attn_mask=attn_mask)
            v = u[..., : self.shared_dim] @ self.A.T + u[..., self.shared_dim :] @ self.Cs[k]
            scale = torch.clamp(h.norm(dim=-1, keepdim=True) / (v.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
            alpha_k = torch.tanh(self.gate_logits[k]) / float(self.passes)
            h = h + alpha_k * (v * scale)
        return h


class TokenCompressedRecurrence(nn.Module):
    """Bidirectional coarse-to-fine token-compressed recurrence control (SpiralFormer-style)."""

    def __init__(self, d_model: int = 768, swiglu_dim: int = 1024, latent_slots: List[int] = (64, 128, 192), alpha_init: float = 0.02):
        super().__init__()
        self.latent_slots = list(latent_slots)
        self.passes = len(self.latent_slots)
        self.core = NarrowSwiGLUBlock(width=d_model, swiglu_dim=swiglu_dim)
        self.routers = nn.ModuleList([nn.Linear(d_model, m, bias=False) for m in self.latent_slots])
        init_a = math.atanh(self.passes * alpha_init)
        self.gate_logits = nn.Parameter(torch.full((self.passes,), init_a))

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        h = h0
        for k, router in enumerate(self.routers):
            # Dynamic soft token aggregation -> full-width processing -> broadcast recovery
            assign = F.softmax(router(h), dim=1)       # (B, L, m_k) normalized over L
            pooled = torch.einsum("blm,bld->bmd", assign, h)
            u_coarse = self.core.forward_increment(pooled)
            deassign = F.softmax(router(h), dim=-1)    # (B, L, m_k) normalized over m_k
            v = torch.einsum("blm,bmd->bld", deassign, u_coarse)
            scale = torch.clamp(h.norm(dim=-1, keepdim=True) / (v.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
            alpha_k = torch.tanh(self.gate_logits[k]) / float(self.passes)
            h = h + alpha_k * (v * scale)
        return h
