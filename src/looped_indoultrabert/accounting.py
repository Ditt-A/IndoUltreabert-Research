"""Exact analytical MACs, parameter counts, and width-scaled LR utilities (NumPy-free)."""

from dataclasses import dataclass
from typing import Dict, List


def block_forward_macs(seq_len: int, width: int, swiglu_dim: int) -> int:
    """Leading forward MACs for a global bidirectional self-attention + SwiGLU block."""
    return 4 * seq_len * width * width + 3 * seq_len * width * swiglu_dim + 2 * seq_len * seq_len * width


def narrow_recurrent_macs(seq_len: int, d_model: int, width: int, swiglu_dim: int, passes: int) -> int:
    """Forward MACs for K passes of projected narrow residual block (read + core + write per pass)."""
    return passes * (2 * seq_len * d_model * width + block_forward_macs(seq_len, width, swiglu_dim))


def token_compressed_macs(seq_len: int, d_model: int, swiglu_dim: int, latent_slots: List[int]) -> int:
    """Forward MACs for progressive token-compressed passes of width d_model over m_k slots."""
    return sum(block_forward_macs(m, d_model, swiglu_dim) for m in latent_slots)


def shared_private_params(d_model: int, width: int, swiglu_dim: int, shared_dim: int, passes: int) -> int:
    """Core matrix parameter count excluding RMSNorm gains and scalar gates."""
    priv = width - shared_dim
    core = 4 * width * width + 3 * width * swiglu_dim
    projs = d_model * shared_dim + 2 * passes * d_model * priv
    return core + projs


def width_scaled_lr(width: int, base_lr: float = 5e-5, lr_at_256: float = 2e-4) -> float:
    """muP-inspired width-scaled learning rate: eta(w) = eta(256) * (256 / w)."""
    if width <= 0:
        return base_lr
    return lr_at_256 * (256.0 / float(width))


def estimate_fertility_tokens(num_words: int, fertility: float = 2.4) -> int:
    """Convert target Indonesian word count to UltraBERT subword tokens."""
    return int(round(num_words * fertility))


@dataclass
class ArmBudget:
    name: str
    gmacs: float
    core_params: int
    mod_lr: float


def summarize_arm(name: str, cfg: Dict, seq_len: int = 512, d_model: int = 768) -> ArmBudget:
    arm_type = cfg["type"]
    w = int(cfg.get("width", 0))
    k = int(cfg.get("passes", 0))
    f = int(cfg.get("swiglu_dim", 0))
    s = int(cfg.get("shared_dim", 0))

    if arm_type == "none":
        macs, params = 0, 0
    elif arm_type in ("shared_private", "fully_shared", "untied_independent"):
        macs = narrow_recurrent_macs(seq_len, d_model, w, f, k)
        if arm_type == "fully_shared":
            params = 4 * w * w + 3 * w * f + d_model * w
        elif arm_type == "untied_independent":
            params = 4 * w * w + 3 * w * f + 2 * k * d_model * w
        else:
            params = shared_private_params(d_model, w, f, s, k)
    elif arm_type == "unshared_narrow":
        macs = narrow_recurrent_macs(seq_len, d_model, w, f, k)
        priv = w - s
        params = k * (4 * w * w + 3 * w * f) + d_model * s + 2 * k * d_model * priv
    elif arm_type == "single_pass":
        macs = narrow_recurrent_macs(seq_len, d_model, w, f, 1)
        params = 4 * w * w + 3 * w * f + 2 * d_model * w
    elif arm_type == "full_width":
        macs = k * block_forward_macs(seq_len, w, f)
        params = 4 * w * w + 3 * w * f
    elif arm_type == "token_compressed":
        macs = token_compressed_macs(seq_len, d_model, f, cfg["latent_slots"])
        params = 4 * w * w + 3 * w * f
    else:
        raise ValueError(f"Unknown arm type: {arm_type}")

    return ArmBudget(
        name=name,
        gmacs=macs / 1e9,
        core_params=params,
        mod_lr=width_scaled_lr(w),
    )
