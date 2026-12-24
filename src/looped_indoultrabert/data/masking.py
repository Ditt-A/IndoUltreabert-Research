"""Whole-word dual-rate (WD) masking & rate-balanced per-sequence MLM loss (Eq. 1)."""

from typing import List, Tuple
import numpy as np


def sample_dual_rate_assignment(
    batch_size: int = 40,
    low_count: int = 32,
    high_count: int = 8,
    low_rate: float = 0.05,
    high_rate: float = 0.50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-sequence masking rates and boolean head flags (0=low-rate, 1=high-rate)."""
    assert low_count + high_count == batch_size
    rng = np.random.default_rng(seed)
    rates = np.array([low_rate] * low_count + [high_rate] * high_count, dtype=np.float32)
    head_ids = np.array([0] * low_count + [1] * high_count, dtype=np.int64)
    perm = rng.permutation(batch_size)
    return rates[perm], head_ids[perm]


def rate_balanced_mlm_loss_numpy(per_token_nll: List[np.ndarray]) -> float:
    """Exact Eq. (1): average NLL inside each sequence first, then average equally over batch B."""
    seq_losses = [float(np.mean(nll)) if len(nll) > 0 else 0.0 for nll in per_token_nll]
    return float(np.mean(seq_losses))
