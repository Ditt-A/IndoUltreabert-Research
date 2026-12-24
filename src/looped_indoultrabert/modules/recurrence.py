"""PyTorch implementation of Shared-Private Bottleneck Recurrence for UltraBERT."""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_indoultrabert.modules.projections import build_orthonormal_shared_private_basis


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def _apply_rope(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    # x: (B, n_heads, L, head_dim)
    _, _, seq_len, hd = x.shape
    half = hd // 2
    freqs = torch.exp(-math.log(theta) * torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # (L, half)
    cos = ang.cos()[None, None, :, :].type_as(x)
    sin = ang.sin()[None, None, :, :].type_as(x)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class NarrowSwiGLUBlock(nn.Module):
    """Pre-RMSNorm bidirectional Transformer block with RoPE and SwiGLU."""

    def __init__(self, width: int = 256, swiglu_dim: int = 384, head_dim: int = 64, rope_theta: float = 10000.0):
        super().__init__()
        assert width % head_dim == 0
        self.n_heads = width // head_dim
        self.head_dim = head_dim
        self.rope_theta = rope_theta

        self.norm1 = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

        self.norm2 = RMSNorm(width)
        self.w_gate_up = nn.Linear(width, 2 * swiglu_dim, bias=False)
        self.w_down = nn.Linear(swiglu_dim, width, bias=False)

    def forward_increment(self, z: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return U_k = F_theta(Z_k) - Z_k directly without re-injecting Z_k."""
        B, L, W = z.shape
        h = self.norm1(z)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, self.rope_theta)
        k = _apply_rope(k, self.rope_theta)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, W)
        attn_inc = self.out_proj(attn_out)

        mid = z + attn_inc
        g, u = self.w_gate_up(self.norm2(mid)).chunk(2, dim=-1)
        mlp_inc = self.w_down(F.silu(g) * u)
        return attn_inc + mlp_inc


class SharedPrivateBottleneckRecurrence(nn.Module):
    """
    Token-aligned K-pass bottleneck recurrence inserted after UltraBERT block 12.
    Supports tied shared-private (ours), untied independent, and fully shared projections.
    """

    def __init__(
        self,
        d_model: int = 768,
        width: int = 256,
        swiglu_dim: int = 384,
        shared_dim: int = 64,
        passes: int = 3,
        alpha_init: float = 0.02,
        mode: str = "shared_private",
        seed: int = 42,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert mode in ("shared_private", "untied_independent", "fully_shared")
        self.d_model = d_model
        self.width = width
        self.shared_dim = shared_dim
        self.private_dim = width - shared_dim
        self.passes = passes
        self.mode = mode
        self.eps = eps

        self.core = NarrowSwiGLUBlock(width=width, swiglu_dim=swiglu_dim)

        # Bounded scalar gate: alpha_k = (1/K) * tanh(a_k)
        init_a = math.atanh(max(min(passes * alpha_init, 0.99), -0.99))
        self.gate_logits = nn.Parameter(torch.full((passes,), init_a))

        if mode == "fully_shared":
            A, _, _ = build_orthonormal_shared_private_basis(d_model, width, 0, 0, seed)
            self.A = nn.Parameter(torch.tensor(A, dtype=torch.float32))
        else:
            A, Bs, Cs = build_orthonormal_shared_private_basis(d_model, shared_dim, self.private_dim, passes, seed)
            if mode == "shared_private":
                self.A = nn.Parameter(torch.tensor(A, dtype=torch.float32))
                self.Bs = nn.ParameterList([nn.Parameter(torch.tensor(b, dtype=torch.float32)) for b in Bs])
                self.Cs = nn.ParameterList([nn.Parameter(torch.tensor(c, dtype=torch.float32)) for c in Cs])
            else:  # untied_independent: same orthonormal init, untied during training
                self.A_reads = nn.ParameterList([nn.Parameter(torch.tensor(A, dtype=torch.float32)) for _ in range(passes)])
                self.A_writes = nn.ParameterList([nn.Parameter(torch.tensor(A.T.copy(), dtype=torch.float32)) for _ in range(passes)])
                self.Bs = nn.ParameterList([nn.Parameter(torch.tensor(b, dtype=torch.float32)) for b in Bs])
                self.Cs = nn.ParameterList([nn.Parameter(torch.tensor(c, dtype=torch.float32)) for c in Cs])

    def _project_read(self, h: torch.Tensor, k: int) -> torch.Tensor:
        if self.mode == "fully_shared":
            return h @ self.A
        A_k = self.A if self.mode == "shared_private" else self.A_reads[k]
        return torch.cat([h @ A_k, h @ self.Bs[k]], dim=-1)

    def _project_write(self, u: torch.Tensor, k: int) -> torch.Tensor:
        if self.mode == "fully_shared":
            return u @ self.A.T
        u_s, u_p = u[..., : self.shared_dim], u[..., self.shared_dim :]
        A_w = self.A.T if self.mode == "shared_private" else self.A_writes[k]
        return u_s @ A_w + u_p @ self.Cs[k]

    def forward(
        self,
        h0: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        num_passes: Optional[int] = None,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        K = self.passes if num_passes is None else num_passes
        h = h0
        stats: Dict[str, List[float]] = {"alphas": [], "update_ratios": []}

        for k in range(K):
            k_idx = min(k, self.passes - 1)
            z_k = self._project_read(h, k_idx)
            u_k = self.core.forward_increment(z_k, attn_mask=attn_mask)
            v_k = self._project_write(u_k, k_idx)

            # Per-token norm cap: ||v_hat||_2 <= ||h||_2
            h_norm = h.norm(dim=-1, keepdim=True)
            v_norm = v_k.norm(dim=-1, keepdim=True)
            scale = torch.clamp(h_norm / (v_norm + self.eps), max=1.0)
            v_hat = v_k * scale

            alpha_k = torch.tanh(self.gate_logits[k_idx]) / float(self.passes)
            h_next = h + alpha_k * v_hat

            if return_stats:
                with torch.no_grad():
                    ratio = (alpha_k.abs() * v_hat.norm()) / (h.norm() + self.eps)
                    stats["alphas"].append(float(alpha_k.detach().item()))
                    stats["update_ratios"].append(float(ratio.detach().item()))
            h = h_next

        return h, stats
